"""Выгрузка логов по списку адресов и/или topic0 через HyperSync от блока до текущей высоты.

Пример: .venv/bin/python -m legacy.fetch_by_filter configurator 16291000 --address 0x64b7...
        .venv/bin/python -m legacy.fetch_by_filter chainlink 16291000 --topic0 0x0559...
Результат: data/raw/<метка>/ с файлами logs, transactions, blocks в формате parquet.
"""

import argparse
import asyncio
import os
import time

import hypersync
from dotenv import load_dotenv
from hypersync import BlockField, LogField, TransactionField

from aave_sim.paths import ENV_FILE, RAW

HYPERSYNC_URL = "https://eth.hypersync.xyz"


async def main(args):
    # Читаем токен из .env рядом со скриптом
    load_dotenv(ENV_FILE)
    client = hypersync.HypersyncClient(hypersync.ClientConfig(
        url       = HYPERSYNC_URL,
        api_token = os.environ["ENVIO_API_TOKEN"],
    ))

    # Фильтр логов: адреса и/или первая тема
    selection = hypersync.LogSelection(
        address = args.address or None,
        topics  = [args.topic0] if args.topic0 else None,
    )
    query = hypersync.Query(
        from_block      = args.from_block,
        logs            = [selection],
        join_mode       = hypersync.JoinMode.DEFAULT,
        field_selection = hypersync.FieldSelection(
            block       = [BlockField.NUMBER, BlockField.TIMESTAMP],
            log         = [f.value for f in LogField if f != LogField.REMOVED],
            transaction = [] if args.no_tx else [
                TransactionField.HASH, TransactionField.BLOCK_NUMBER, TransactionField.FROM,
                TransactionField.TO, TransactionField.GAS_USED, TransactionField.EFFECTIVE_GAS_PRICE,
                TransactionField.STATUS, TransactionField.SIGHASH,
            ],
        ),
    )

    # Пишем parquet и замеряем время
    out = RAW / args.label
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    await client.collect_parquet(str(out), query, hypersync.StreamConfig())
    print(f"{args.label}: готово за {time.time() - t0:.1f} с → {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("label")
    p.add_argument("from_block", type=int)
    p.add_argument("--address", nargs="*")
    p.add_argument("--topic0", nargs="*")
    p.add_argument("--no-tx", action="store_true")   # без транзакций — для массовых логов вроде цен
    asyncio.run(main(p.parse_args()))
