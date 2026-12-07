"""Тип каждого адреса, участвовавшего в пуле Aave v3 Core: обычный кошелёк (EOA), контракт или EOA с делегированием EIP-7702.

Код берётся через eth_getCode на последнем блоке (архив не нужен) пакетными JSON-RPC запросами к публичному узлу.
Пример: .venv/bin/python -m legacy.address_types
Результат: data/address_types.parquet (address, kind, code_size).
"""

import json
import ssl
import time
import urllib.request

import certifi
import polars as pl
from hypersync import signature_to_topic0

from aave_sim.paths import RAW
from . import LEGACY_INTERIM

RPC        = "https://ethereum-rpc.publicnode.com"
BATCH      = 50                                    # адресов в одном пакетном запросе
PAUSE      = 0.5                                   # пауза между запросами, чтобы узел не отвечал 429
POOL_DIR   = RAW / "2023-01-01_2026-11-09"
OUT        = LEGACY_INTERIM / "address_types.parquet"
PART       = LEGACY_INTERIM / "address_types.part.parquet"     # промежуточный результат для продолжения
SSL_CTX    = ssl.create_default_context(cafile=certifi.where())   # у Python из uv нет системных сертификатов


# topic0 событий пула, где во 2-й/3-й теме лежат адреса пользователей
def topic(sig):
    return bytes.fromhex(signature_to_topic0(sig)[2:])


USER_EVENTS = [
    topic("Supply(address,address,address,uint256,uint16)"),
    topic("Withdraw(address,address,address,uint256)"),
    topic("Borrow(address,address,address,uint256,uint8,uint256,uint16)"),
    topic("Repay(address,address,address,uint256,bool)"),
    topic("LiquidationCall(address,address,address,uint256,uint256,address,bool)"),
]
LIQ = USER_EVENTS[-1]


# Собираем все адреса: из тем событий, ликвидаторов из data и отправителей транзакций
def collect_addresses():
    logs = pl.read_parquet(POOL_DIR / "logs.parquet", columns=["topic0", "topic2", "topic3", "data"])
    logs = logs.filter(pl.col("topic0").is_in(USER_EVENTS))
    addrs = set()
    for col in ("topic2", "topic3"):
        addrs |= {b[-20:] for b in logs[col].drop_nulls().to_list()}
    addrs |= {d[76:96] for d in logs.filter(pl.col("topic0") == LIQ)["data"].to_list()}   # ликвидатор — 3-е слово data
    txs = pl.read_parquet(POOL_DIR / "transactions.parquet", columns=["from", "to"])
    addrs |= set(txs["from"].drop_nulls().to_list()) | set(txs["to"].drop_nulls().to_list())
    addrs.discard(b"\x00" * 20)
    return sorted("0x" + a.hex() for a in addrs)


# Один пакетный запрос eth_getCode с повторами при ошибках сети
def get_codes(batch):
    body = json.dumps([
        {"jsonrpc": "2.0", "id": i, "method": "eth_getCode", "params": [a, "latest"]}
        for i, a in enumerate(batch)
    ]).encode()
    for attempt in range(8):
        try:
            req = urllib.request.Request(RPC, body, {"content-type": "application/json", "user-agent": "diploma-research"})
            with urllib.request.urlopen(req, timeout=60, context=SSL_CTX) as response:
                res = json.load(response)
            res = sorted(res, key=lambda r: r["id"])
            # Код относится к адресу только при полном наборе идентификаторов запроса.
            if [r["id"] for r in res] != list(range(len(batch))):
                raise ValueError("Узел вернул неполный пакет eth_getCode")
            return [r["result"] for r in res]
        except Exception:
            time.sleep(2 ** attempt * 5)
    raise RuntimeError("узел не отвечает")


# Классификация по байткоду
def kind(code):
    if code in ("0x", None):
        return "eoa"
    if code.startswith("0xef0100"):        # EIP-7702: кошелёк, делегировавший выполнение контракту
        return "eoa_7702"
    return "contract"


def main():
    addrs = collect_addresses()
    # Продолжаем с места остановки: уже готовые адреса берём из частичного файла
    done = pl.read_parquet(PART) if PART.exists() else pl.DataFrame(schema={"address": pl.String, "kind": pl.String, "code_size": pl.Int64})
    todo = sorted(set(addrs) - set(done["address"].to_list()))
    print(len(addrs), "адресов, осталось", len(todo), flush=True)
    rows, t0 = [], time.time()
    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        for a, c in zip(batch, get_codes(batch), strict=True):
            rows.append((a, kind(c), (len(c) - 2) // 2))
        time.sleep(PAUSE)
        # Каждые 100 пакетов сохраняем прогресс и печатаем оценку времени
        if (i // BATCH) % 100 == 99 or i + BATCH >= len(todo):
            done = pl.concat([done, pl.DataFrame(rows, schema=done.schema, orient="row")])
            done.write_parquet(PART)
            rows = []
            left = (len(todo) - i - BATCH) / (i + BATCH) * (time.time() - t0)
            print(f"{i + BATCH}/{len(todo)}, осталось ~{left / 60:.0f} мин", flush=True)
    done.write_parquet(OUT)
    PART.unlink()
    print(done.group_by("kind").len(), flush=True)


if __name__ == "__main__":
    main()
