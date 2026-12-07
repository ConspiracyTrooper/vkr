"""Источники Aave v3 Core для воспроизводимой выгрузки и локальной обработки."""

import json
import os
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

import hypersync
import polars as pl
from dotenv import load_dotenv
from hypersync import BlockField, LogField, TransactionField

from ..paths import ENV_FILE, RAW, ROOT
from .decode import RESERVE_INITIALIZED, addr, topic

HYPERSYNC_URL = "https://eth.hypersync.xyz"
AAVE_V3_POOL  = "0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2"
START      = 16_291_000
HISTORY_END = 26_371_184
PART_SIZE  = 100_000
PROVIDER   = "0x2f39d218133afab8f2b819b1066c7e434ad94e9e"
CONFIG     = "0x64b761d848206f447fe2dd461b0c635ec39ebb27"
ORACLE     = "0x54586be62e3c3580375ae3723c145253060ca0c2"
ZERO       = "0x" + "0" * 40
RESERVE    = topic(RESERVE_INITIALIZED)
TOKEN_INIT = topic("Initialized(address,address,address,address,uint8,string,string,bytes)")
NEW_ORACLE = topic("PriceOracleUpdated(address,address)")
API        = RAW / "hypersync"
HISTORICAL_RAW     = {
    "pool": RAW / "2023-01-01_2026-11-09",
    "config": RAW / "config_oracle",
    "tokens": RAW / "tokens",
    "blocks": RAW / "blocks",
}
LOG_STREAMS = ("pool", "config", "tokens")
TX_CONTEXT  = ("from", "gas_used", "effective_gas_price")

# Версия сборщика совпадает с версией проекта в зафиксированной ревизии.
with (ROOT / "pyproject.toml").open("rb") as project_file:
    ETL_VERSION = tomllib.load(project_file)["project"]["version"]


# Отсутствие следующего диапазона допускает чтение сохранённого граничного заголовка.
class CoverageGap(ValueError):
    pass


# Число строк читается из метаданных Parquet без распаковки логов.
def parquet_rows(path):
    if not path.is_file():
        raise FileNotFoundError(f"Отсутствует обязательный файл выгрузки: {path}")
    return pl.scan_parquet(path).select(pl.len()).collect().item()


# При публикации и повторном использовании требуем одно и то же покрытие.
def part_inventory(directory, start, end, streams):
    counts = {stream: parquet_rows(directory / stream / "logs.parquet") for stream in streams}
    # Последний заголовок нужен для длительности окна, даже если в нём нет логов.
    numbers = pl.read_parquet(directory / "blocks" / "blocks.parquet", columns=["number"])["number"]
    if not numbers.sort().equals(pl.int_range(start, end + 1, dtype=numbers.dtype, eager=True)):
        raise ValueError(f"Неполные или повторяющиеся блоки в выгрузке {directory}")
    if counts["pool"]:
        pool   = directory / "pool"
        hashes = pl.scan_parquet(pool / "logs.parquet").select(pl.col("transaction_hash").unique())
        txs    = pl.scan_parquet(pool / "transactions.parquet").drop_nulls(TX_CONTEXT).select("hash")
        if hashes.join(txs, left_on="transaction_hash", right_on="hash", how="anti").limit(1).collect().height:
            raise ValueError(f"Неполный контекст транзакций пула в {directory}")
    return counts


# До появления счётчиков манифест описывал только границы диапазона.
def verify_part(directory, meta):
    expected = meta.get("log_rows")
    if "etl_version" in meta and not isinstance(expected, dict):
        raise ValueError(f"В манифесте {directory} отсутствуют счётчики потоков")
    streams = LOG_STREAMS if expected is None else (*LOG_STREAMS, "provider")
    counts  = part_inventory(directory, meta["start"], meta["end"], streams)
    for stream, count in counts.items():
        if expected is not None and count != expected.get(stream):
            raise ValueError(f"Неверное число логов {stream} в {directory}: {count}, ожидалось {expected.get(stream)}")


# Индексируем только полностью записанные диапазоны.
def api_parts():
    for file in API.glob("*/manifest.json"):
        if file.parent.name.startswith("."):
            continue
        meta = json.loads(file.read_text())
        yield meta["start"], meta["end"], file.parent, meta


# API имеет приоритет над локальной копией в пределах принятого диапазона.
def sources(start, end):
    cursor = start
    for lo, hi, directory, meta in sorted(api_parts()):
        if hi <= cursor or lo >= end:
            continue
        if lo > cursor:
            if min(lo, end) > HISTORY_END:
                raise CoverageGap(f"Разрыв входных диапазонов после блока {cursor - 1}")
            yield cursor, min(lo, end), HISTORICAL_RAW
        verify_part(directory, meta)
        yield max(lo, cursor), min(hi, end), {k: directory / k for k in HISTORICAL_RAW}
        cursor = min(hi, end)
    if cursor < end:
        if end > HISTORY_END:
            raise CoverageGap(f"Нет непрерывного сырья для [{cursor}, {end}). Сначала выполни fetch.")
        yield cursor, end, HISTORICAL_RAW


# Пустая выгрузка сохраняет типы полей HyperSync.
def empty_logs():
    return pl.DataFrame(schema={
        "block_number": pl.UInt64, "log_index": pl.UInt64, "transaction_index": pl.UInt64,
        **dict.fromkeys(("transaction_hash", "block_hash", "address", "data",
                         "topic0", "topic1", "topic2", "topic3"), pl.Binary),
    })


# Читаем ограниченный диапазон с pushdown до загрузки Parquet в память.
def range_frame(path, key, start, end):
    return pl.scan_parquet(path).filter(pl.col(key).is_between(start, end, closed="left"))


# Блоки полные, включая блоки без событий Aave.
def block_scan(start, end, directories):
    path = directories["blocks"] / "blocks.parquet"
    return range_frame(path, "number", start, end).select(
        pl.col("number").cast(pl.Int64).alias("block_number"),
        pl.from_epoch(pl.col("timestamp").bin.encode("hex").str.to_integer(base=16)).alias("time"),
        pl.col("base_fee_per_gas").bin.encode("hex").str.to_integer(base=16).alias("base_fee_wei"),
    )


# Контекст транзакции берём только для логов, где он используется декодером.
def logs_at(source, start, end, blocks=None, signature=None):
    path = source / "logs.parquet"
    schema = empty_logs()
    if not path.is_file():
        raise FileNotFoundError(f"Отсутствует обязательный файл логов: {path}")
    logs = range_frame(path, "block_number", start, end).select(schema.columns)
    if signature is not None:
        logs = logs.filter(pl.col("topic0") == signature)
    if blocks is not None:
        logs = logs.join(blocks.select(pl.col("block_number").cast(pl.UInt64), "time").lazy(), on="block_number")
        tx_path = source / "transactions.parquet"
        if tx_path.exists():
            txs = range_frame(tx_path, "block_number", start, end).select("hash", *TX_CONTEXT)
            logs = logs.join(txs, left_on="transaction_hash", right_on="hash", how="left", validate="m:1")
    return logs.collect().sort("block_number", "log_index")


# Новый резерв обнаруживаем по логам официального конфигуратора, без ручного списка токенов.
def tracked_tokens(config):
    tokens = set()
    for row in config.filter(pl.col("topic0") == RESERVE).iter_rows(named=True):
        data = row["data"]
        tokens.update((addr(row["topic2"]), addr(data[:32]), addr(data[32:64])))
    return sorted(tokens - {ZERO, None})


# Сохраняем блоки и транзакции вместе с логами.
async def collect(client, directory, start, end, addresses, *, blocks=False, tx=False):
    directory.mkdir()
    # До первого листинга у потока токенов пустой список отслеживаемых адресов.
    if not addresses and not blocks:
        empty_logs().write_parquet(directory / "logs.parquet")
        return
    query = hypersync.Query(
        from_block=start, to_block=end, include_all_blocks=blocks,
        logs=[hypersync.LogSelection(address=addresses)] if addresses else None,
        join_mode=hypersync.JoinMode.DEFAULT,
        field_selection=hypersync.FieldSelection(
            block=[BlockField.NUMBER, BlockField.TIMESTAMP, BlockField.BASE_FEE_PER_GAS] if blocks else [],
            log=[f.value for f in LogField if f != LogField.REMOVED] if addresses else [],
            transaction=[TransactionField.HASH, TransactionField.BLOCK_NUMBER, TransactionField.FROM,
                         TransactionField.TO, TransactionField.GAS_USED,
                         TransactionField.EFFECTIVE_GAS_PRICE, TransactionField.STATUS] if tx else [],
        ),
    )
    await client.collect_parquet(str(directory), query, hypersync.StreamConfig())
    # HyperSync может не создать файл для успешно завершённого пустого потока.
    if not blocks and not (directory / "logs.parquet").exists():
        empty_logs().write_parquet(directory / "logs.parquet")


# Публикуем диапазон атомарно после проверки сплошного покрытия блоков.
async def fetch(start, end):
    for lo, hi, path, meta in api_parts():
        if (lo, hi) == (start, end):
            verify_part(path, meta)
            return path
        if start < hi and lo < end:
            raise ValueError(f"Диапазон пересекается с уже сохранённым [{lo}, {hi})")
    load_dotenv(ENV_FILE)
    if not os.environ.get("ENVIO_API_TOKEN"):
        raise ValueError("Задай ENVIO_API_TOKEN в окружении или в Код/.env")
    client = hypersync.HypersyncClient(hypersync.ClientConfig(
        url=HYPERSYNC_URL, api_token=os.environ["ENVIO_API_TOKEN"],
        http_req_timeout_millis=15_000, max_num_retries=2,
    ))
    if await client.get_chain_id() != 1 or await client.get_height() <= end:
        raise ValueError("HyperSync не подтвердил Ethereum mainnet и требуемую высоту")
    history = [logs_at(src["config"], lo, hi) for lo, hi, src in sources(START, start)]
    API.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=API, prefix=".fetch-") as tmp:
        work = Path(tmp)
        await collect(client, work / "provider", start, end, [PROVIDER])
        provider = logs_at(work / "provider", start, end)
        updates  = pl.concat([*history, provider]).filter(pl.col("topic0") == NEW_ORACLE)
        oracles  = {ORACLE, *(addr(v) for v in updates["topic2"])} - {ZERO, None}
        await collect(client, work / "config", start, end, [PROVIDER, CONFIG, *sorted(oracles)])
        config = logs_at(work / "config", start, end)
        tokens = tracked_tokens(pl.concat([*history, config]))
        await collect(client, work / "tokens", start, end, tokens)
        await collect(client, work / "pool", start, end, [AAVE_V3_POOL], tx=True)
        await collect(client, work / "blocks", start, end + 1, [], blocks=True)
        manifest = {
            "etl_version": ETL_VERSION, "chain_id": 1, "start": start, "end": end, "pool": AAVE_V3_POOL,
            "source": HYPERSYNC_URL, "tokens": tokens, "oracles": sorted(oracles),
            "log_rows": part_inventory(work, start, end, (*LOG_STREAMS, "provider")),
        }
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2))
        destination = API / f"{start}_{end}"
        work.rename(destination)
        return destination
