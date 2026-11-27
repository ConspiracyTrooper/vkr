"""Выгрузка (1) всех блоков: время, базовая комиссия, газ; (2) транзакций, адресованных пулу Aave v3, включая неуспешные.

Пример: .venv/bin/python -m legacy.fetch_blocks_txs blocks 16291000
        .venv/bin/python -m legacy.fetch_blocks_txs pool_txs 16291000
"""

import asyncio
import os
import sys
import time

import hypersync
from dotenv import load_dotenv
from hypersync import BlockField, TransactionField

from aave_sim.paths import ENV_FILE, RAW

HYPERSYNC_URL = "https://eth.hypersync.xyz"
AAVE_V3_POOL  = "0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2"


async def main(kind, from_block):
    # Читаем токен из .env рядом со скриптом
    load_dotenv(ENV_FILE)
    client = hypersync.HypersyncClient(hypersync.ClientConfig(
        url       = HYPERSYNC_URL,
        api_token = os.environ["ENVIO_API_TOKEN"],
    ))

    # Ряд блоков — для стоимости газа во времени
    if kind == "blocks":
        query = hypersync.Query(
            from_block         = from_block,
            include_all_blocks = True,
            field_selection    = hypersync.FieldSelection(block=[
                BlockField.NUMBER, BlockField.TIMESTAMP, BlockField.BASE_FEE_PER_GAS,
                BlockField.GAS_USED, BlockField.GAS_LIMIT,
            ]),
        )
    # Прямые вызовы пула, включая отклонённые (у отклонённых нет логов)
    else:
        query = hypersync.Query(
            from_block      = from_block,
            transactions    = [hypersync.TransactionSelection(to=[AAVE_V3_POOL])],
            field_selection = hypersync.FieldSelection(
                block       = [BlockField.NUMBER, BlockField.TIMESTAMP],
                transaction = [
                    TransactionField.HASH, TransactionField.BLOCK_NUMBER, TransactionField.FROM,
                    TransactionField.TO, TransactionField.GAS_USED, TransactionField.EFFECTIVE_GAS_PRICE,
                    TransactionField.STATUS, TransactionField.SIGHASH, TransactionField.INPUT,
                ],
            ),
        )

    # Пишем parquet и замеряем время
    out = RAW / kind
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    await client.collect_parquet(str(out), query, hypersync.StreamConfig())
    print(f"{kind}: готово за {time.time() - t0:.1f} с → {out}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2])))
