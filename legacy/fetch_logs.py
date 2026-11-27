"""Выгрузка сырых событий пула Aave v3 (Ethereum) через HyperSync за период дат.

Пример: .venv/bin/python -m legacy.fetch_logs 2025-10-01 2025-11-01
Результат: data/raw/<начало>_<конец>/ с файлами logs, transactions, blocks в формате parquet.
"""

import asyncio
import os
import sys
import time
from datetime import datetime, timezone

import hypersync
from dotenv import load_dotenv
from hypersync import BlockField, LogField, TransactionField

from aave_sim.paths import ENV_FILE, RAW

HYPERSYNC_URL = "https://eth.hypersync.xyz"
AAVE_V3_POOL  = "0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2"   # Aave v3 Ethereum Core


# Время блока по его номеру
async def block_timestamp(client, number):
    query = hypersync.Query(
        from_block         = number,
        to_block           = number + 1,
        include_all_blocks = True,
        field_selection    = hypersync.FieldSelection(block=[BlockField.NUMBER, BlockField.TIMESTAMP]),
    )
    res = await client.get(query)
    return int(res.data.blocks[0].timestamp, 16)


# Бинарный поиск первого блока с временем не раньше ts
async def first_block_at(client, ts, height):
    lo, hi = 0, height
    while lo < hi:
        mid = (lo + hi) // 2
        if await block_timestamp(client, mid) < ts:
            lo = mid + 1
        else:
            hi = mid
    return lo


async def main(start, end):
    # Читаем токен из .env рядом со скриптом
    load_dotenv(ENV_FILE)
    client = hypersync.HypersyncClient(hypersync.ClientConfig(
        url       = HYPERSYNC_URL,
        api_token = os.environ["ENVIO_API_TOKEN"],
    ))

    # Переводим даты в диапазон блоков
    ts_start   = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp())
    ts_end     = int(datetime.fromisoformat(end).replace(tzinfo=timezone.utc).timestamp())
    height     = await client.get_height()
    from_block = await first_block_at(client, ts_start, height)
    to_block   = await first_block_at(client, ts_end, height)
    print(f"Блоки {from_block}–{to_block} ({to_block - from_block} шт.)")

    # Все события пула + транзакции, в которых они были, + время блоков
    query = hypersync.Query(
        from_block      = from_block,
        to_block        = to_block,
        logs            = [hypersync.LogSelection(address=[AAVE_V3_POOL])],
        join_mode       = hypersync.JoinMode.DEFAULT,   # JOIN_ALL тянет и чужие логи тех же транзакций
        field_selection = hypersync.FieldSelection(
            block       = [BlockField.NUMBER, BlockField.TIMESTAMP, BlockField.BASE_FEE_PER_GAS],
            log         = [f.value for f in LogField if f != LogField.REMOVED],
            transaction = [
                TransactionField.HASH, TransactionField.BLOCK_NUMBER, TransactionField.FROM,
                TransactionField.TO, TransactionField.GAS_USED, TransactionField.EFFECTIVE_GAS_PRICE,
                TransactionField.STATUS, TransactionField.SIGHASH,
            ],
        ),
    )

    # Пишем parquet и замеряем время
    out = RAW / f"{start}_{end}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    await client.collect_parquet(str(out), query, hypersync.StreamConfig())
    print(f"Готово за {time.time() - t0:.1f} с → {out}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2]))
