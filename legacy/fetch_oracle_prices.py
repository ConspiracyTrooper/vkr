"""Цены оракула Aave v3 Core в прошлых блоках: AaveOracle.getAssetsPrices для всех активов, уже подключённых к оракулу.

Сетка блоков: каждые 300 блоков (~1 ч) за всю историю; каждые 25 блоков (~5 мин) в окнах стресс-эпизодов;
плюс каждый блок с ликвидацией (для проверки восстановления фактора здоровья).
Запросы идут на несколько бесплатных архивных узлов параллельно, прогресс сохраняется частями.
Пример: .venv/bin/python -m legacy.fetch_oracle_prices
Результат: data/interim/legacy/decoded/v3_core/oracle_prices.parquet (block_number, time, asset, price_usd).
"""

import json
import ssl
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import certifi
import polars as pl

from aave_sim.etl.archive import words
from aave_sim.paths import RAW
from . import LEGACY_DECODED as DEC, LEGACY_INTERIM

ORACLE   = "0x54586bE62E3c3580375aE3723C145253060Ca0C2"
SELECTOR = "9d23d9f2"                             # getAssetsPrices(address[])
NODES    = [                                      # Tenderly и dRPC без ключа не принимают пакеты больше 3 запросов
    "https://eth-mainnet.public.blastapi.io",
    "https://rpc.mevblocker.io",
]
BATCH    = 50                                     # eth_call в одном HTTP-запросе
HOURLY   = 300                                    # шаг основной сетки, блоков
DENSE    = 25                                     # шаг в стресс-окнах, блоков
PARTS    = LEGACY_INTERIM / "oracle_prices_parts"
SSL_CTX  = ssl.create_default_context(cafile=certifi.where())

# Стресс-эпизоды (см. заметку «Стресс-эпизоды в данных»): плотная сетка ±2 дня
STRESS_DAYS = ["2023-03-11", "2024-08-05", "2025-02-03", "2025-04-07", "2025-10-10",
               "2026-01-31", "2026-02-05", "2026-04-19", "2026-06-05", "2026-10-29"]


# Сетка блоков и время каждого блока
def block_grid():
    blocks = pl.read_parquet(RAW / "blocks" / "blocks.parquet", columns=["number", "timestamp"]).select(
        "number", pl.from_epoch(pl.col("timestamp").bin.encode("hex").str.to_integer(base=16)).alias("time"))
    sources = pl.read_parquet(LEGACY_INTERIM / "oracle_sources_history.parquet")
    cfg = pl.read_parquet(DEC / "config_events.parquet").filter(pl.col("event") == "AssetSourceUpdated")
    start = int(cfg["block_number"].min())
    end   = int(blocks["number"].max())
    grid = set(range(start, end, HOURLY))
    # Плотная сетка в окнах стресса
    for d in STRESS_DAYS:
        day = date.fromisoformat(d)
        lo, hi = day - timedelta(days=2), day + timedelta(days=3)
        b = blocks.filter(pl.col("time").dt.date().is_between(lo, hi))["number"]
        grid |= set(range(int(b.min()), int(b.max()), DENSE))
    # Блоки ликвидаций
    grid |= set(pl.read_parquet(DEC / "liquidations.parquet", columns=["block_number"])["block_number"].to_list())
    return sorted(grid), blocks


# Какие активы подключены к оракулу к данному блоку: блок первого AssetSourceUpdated
def asset_starts():
    cfg = pl.read_parquet(DEC / "config_events.parquet").filter(pl.col("event") == "AssetSourceUpdated")
    first = cfg.group_by("subject").agg(pl.col("block_number").min()).sort("block_number")
    return list(zip(first["subject"].to_list(), first["block_number"].to_list()))


# ABI-кодирование вызова getAssetsPrices(address[])
def encode(assets):
    body = f"{32:064x}{len(assets):064x}" + "".join(a[2:].lower().rjust(64, "0") for a in assets)
    return "0x" + SELECTOR + body


# Разбор массива uint256 из ответа
def decode(hexstr):
    offset, count, *prices = words(hexstr, 2)
    if offset != 32 or count != len(prices):
        raise ValueError("Оракул вернул некорректный массив цен")
    return prices


# Один пакет блоков на одном узле; при ошибках — пауза и повтор
def fetch_chunk(args):
    node, chunk = args
    reqs = [{"jsonrpc": "2.0", "id": i, "method": "eth_call",
             "params": [{"to": ORACLE, "data": encode(assets)}, hex(b)]} for i, (b, assets) in enumerate(chunk)]
    body = json.dumps(reqs).encode()
    for attempt in range(8):
        try:
            req = urllib.request.Request(node, body, {"content-type": "application/json", "user-agent": "diploma-research"})
            with urllib.request.urlopen(req, timeout=120, context=SSL_CTX) as response:
                replies = json.load(response)
            # В неполном пакете позиция ответа не совпадает с позицией запроса.
            results = {r["id"]: r.get("result") for r in replies}
            if len(results) != len(replies) or not results.keys() <= set(range(len(chunk))):
                raise ValueError("Архивный узел вернул неожиданные ID запросов")
            rows = []
            for i, (b, assets) in enumerate(chunk):
                result = results.get(i)
                if result in (None, "0x"):
                    continue                     # вызов отклонён — пропускаем блок
                rows.extend((b, a, p / 1e8) for a, p in zip(assets, decode(result), strict=True))
            return rows
        except Exception:
            time.sleep(2 ** attempt)
    return []


def main():
    PARTS.mkdir(parents=True, exist_ok=True)
    grid, blocks = block_grid()
    starts = asset_starts()
    done = set()
    for f in PARTS.glob("*.parquet"):
        done |= set(pl.read_parquet(f, columns=["block_number"])["block_number"].unique().to_list())
    todo = [b for b in grid if b not in done]
    print(f"блоков в сетке {len(grid)}, осталось {len(todo)}", flush=True)

    # Пакеты по BATCH блоков, раздаются узлам по кругу; сохраняем каждые 40 пакетов
    jobs = []
    for i in range(0, len(todo), BATCH):
        chunk = [(b, [a for a, s in starts if s <= b]) for b in todo[i:i + BATCH]]
        jobs.append((NODES[(i // BATCH) % len(NODES)], chunk))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=len(NODES)) as pool:
        for k in range(0, len(jobs), 40):
            rows = [r for part in pool.map(fetch_chunk, jobs[k:k + 40]) for r in part]
            if rows:
                # Имя части уникально между запусками, иначе повторный запуск затрёт прежние части
                pl.DataFrame(rows, schema=["block_number", "asset", "price_usd"], orient="row").write_parquet(PARTS / f"part_{int(t0)}_{k:06d}.parquet")
            left = (len(jobs) - k - 40) / (k + 40) * (time.time() - t0)
            print(f"{min(k + 40, len(jobs))}/{len(jobs)} пакетов, осталось ~{max(left, 0) / 60:.0f} мин", flush=True)

    # Сборка итоговой таблицы со временем блока
    prices = pl.concat([pl.read_parquet(f) for f in PARTS.glob("*.parquet")]).unique(["block_number", "asset"])
    prices = prices.join(blocks.rename({"number": "block_number"}), on="block_number", how="left").sort("block_number", "asset")
    prices.write_parquet(DEC / "oracle_prices.parquet")
    print(prices.shape, "блоков:", prices["block_number"].n_unique(), "пропущено:", len(set(grid) - set(prices["block_number"].unique().to_list())))


if __name__ == "__main__":
    main()
