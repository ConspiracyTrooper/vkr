"""Добавляет суммы в долларах к действиям, ликвидациям и флеш-займам v3 Core по ценам оракула Aave.

Цена берётся из ближайшего предыдущего блока сетки (data/interim/legacy/decoded/v3_core/oracle_prices.parquet):
для ликвидаций — из того же блока, для остального — не старше ~1 часа (в стресс-окнах ~5 минут).
Пример: .venv/bin/python -m legacy.add_usd
Результат: *_usd.parquet рядом с исходными таблицами.
"""

import polars as pl

from aave_sim.paths import LEGACY_DECODED as DEC


# Цена актива на блок: as-of join по блоку внутри каждого актива
def attach_price(df, asset_col, out_col, prices):
    p = prices.select(pl.col("asset").alias(asset_col), "block_number", pl.col("block_number").alias(f"{out_col}_block"), pl.col("price_usd").alias(out_col))
    return df.sort("block_number").join_asof(p.sort("block_number"), on="block_number", by=asset_col, strategy="backward")


def main():
    prices = pl.read_parquet(DEC / "oracle_prices.parquet").select("block_number", "asset", "price_usd")

    # Действия пользователей
    a = attach_price(pl.read_parquet(DEC / "actions.parquet"), "reserve", "price_usd", prices)
    a = a.with_columns((pl.col("amount") * pl.col("price_usd")).alias("amount_usd"),
                       (pl.col("block_number") - pl.col("price_usd_block")).alias("price_lag_blocks"))
    a.write_parquet(DEC / "actions_usd.parquet")
    print("actions: без цены", a["price_usd"].null_count(), "из", a.height, "| медиана лага цены, блоков:", a["price_lag_blocks"].median())

    # Ликвидации: цены залога и долга
    l = pl.read_parquet(DEC / "liquidations.parquet")
    l = attach_price(l, "collateral_asset", "collateral_price_usd", prices)
    l = attach_price(l, "debt_asset", "debt_price_usd", prices)
    l = l.with_columns((pl.col("collateral_seized") * pl.col("collateral_price_usd")).alias("collateral_seized_usd"),
                       (pl.col("debt_to_cover") * pl.col("debt_price_usd")).alias("debt_to_cover_usd"))
    l = l.with_columns((pl.col("collateral_seized_usd") / pl.col("debt_to_cover_usd") - 1).alias("implied_bonus"))
    l.write_parquet(DEC / "liquidations_usd.parquet")
    print("liquidations: без цены", l["debt_price_usd"].null_count(), "| лаг цены 0 блоков:", (l["block_number"] == l["debt_price_usd_block"]).mean())

    # Флеш-займы
    f = attach_price(pl.read_parquet(DEC / "flash_loans.parquet"), "reserve", "price_usd", prices)
    f = f.with_columns((pl.col("amount") * pl.col("price_usd")).alias("amount_usd"))
    f.write_parquet(DEC / "flash_loans_usd.parquet")


if __name__ == "__main__":
    main()
