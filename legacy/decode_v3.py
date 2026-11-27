"""Собирает промежуточные таблицы для прежних исследовательских скриптов."""

import polars as pl

from aave_sim.etl.decode import TOKEN_EVENTS, build_reserves, decode_config, decode_pool, decode_tokens, topic
from aave_sim.etl.sources import LEGACY, TOKEN_INIT
from aave_sim.paths import LEGACY_DECODED


# Используем блоки и транзакции из той же исторической выгрузки, что и логи.
def with_context(logs, src):
    blocks = pl.read_parquet(src / "blocks.parquet").select(
        pl.col("number").alias("block_number"),
        pl.from_epoch(pl.col("timestamp").bin.encode("hex").str.to_integer(base=16)).alias("time"),
    )
    logs = logs.join(blocks, on="block_number", how="left")
    tx_path = src / "transactions.parquet"
    if tx_path.exists():
        txs = pl.read_parquet(tx_path, columns=["hash", "from", "gas_used", "effective_gas_price"]).unique("hash")
        logs = logs.join(txs, left_on="transaction_hash", right_on="hash", how="left")
    return logs


# Записываем исторические таблицы в каталог, который используют legacy-скрипты.
def main():
    LEGACY_DECODED.mkdir(parents=True, exist_ok=True)
    config  = pl.read_parquet(LEGACY["config"] / "logs.parquet")
    tokens  = pl.scan_parquet(LEGACY["tokens"] / "logs.parquet")
    init    = tokens.filter(pl.col("topic0") == TOKEN_INIT).collect()
    reserves = build_reserves(config, init)
    reserves.write_parquet(LEGACY_DECODED / "reserves.parquet")
    print("резервов:", reserves.height, "без децималов:", reserves["decimals"].null_count())

    # Загружаем контекст для событий пула и только распознанных событий токенов.
    decimals = dict(zip(reserves["asset"], reserves["decimals"]))
    pool     = with_context(pl.read_parquet(LEGACY["pool"] / "logs.parquet"), LEGACY["pool"])
    counts, *tables = decode_pool(decimals, pool)
    print(counts)
    names = ("actions", "liquidations", "reserve_rates", "user_flags", "flash_loans")
    for name, frame in zip(names, tables, strict=True):
        frame.write_parquet(LEGACY_DECODED / f"{name}.parquet")
        print(name, frame.shape)
    del pool, tables

    token_logs = tokens.filter(pl.col("topic0").is_in([topic(s) for s in TOKEN_EVENTS.values()])).collect()
    counts, events = decode_tokens(reserves, with_context(token_logs, LEGACY["tokens"]))
    print(counts)
    print("остальные логи токенов:", tokens.select(pl.len()).collect().item() - token_logs.height)
    events.write_parquet(LEGACY_DECODED / "token_events.parquet")
    config = decode_config(with_context(config, LEGACY["config"]))
    config.write_parquet(LEGACY_DECODED / "config_events.parquet")
    print("config_events", config.shape, "нераспознанных:", (config["event"] == "UNKNOWN").sum())


if __name__ == "__main__":
    main()
