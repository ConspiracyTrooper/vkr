"""Квартальные профили адресов Aave Core по наблюдаемым ролям и воскресным срезам."""

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from aave_sim.etl.state import KEY as POSITION_KEY, price_positions, with_oracle_price
from aave_sim.paths import DATA

OUT     = DATA / "processed" / "clustering"
ACTIONS = ("Supply", "Withdraw", "Borrow", "Repay")
COUNTS  = [f"n_{event.lower()}" for event in ACTIONS]
VOLUMES = [f"usd_{event.lower()}" for event in ACTIONS]
KEY     = ["user", "quarter"]


# Часы только тех кварталов, для которых окно ETL содержит все блоки.
def quarter_clock(dataset):
    meta   = json.loads((dataset / "manifest.json").read_text())
    blocks = pl.read_parquet(dataset / "blocks.parquet", columns=["block_number", "time"])
    # Старые пилоты подтверждают покрытие только между фактическими заголовками в файле.
    before = meta.get("before_start_time")
    lower  = datetime.fromisoformat(before) if before else blocks["time"].min() - timedelta(microseconds=1)
    upper  = datetime.fromisoformat(meta["end_time"]) if "end_time" in meta else blocks["time"].max()
    start  = pl.col("time").dt.truncate("1q")
    clock  = blocks.filter((start > lower) & (start.dt.offset_by("1q") <= upper))
    if clock.is_empty():
        raise ValueError("Окно ETL не покрывает ни одного полного квартала")
    return clock.with_columns(start.dt.date().alias("quarter"))


# На каждое воскресенье обновляем только ключи с изменениями после прошлого среза.
def sunday_states(history, closes, keys, order):
    latest   = history.head(0).collect()
    previous = -1
    for block in closes["block_number"]:
        week    = pl.col("block_number").is_between(previous, block, closed="right")
        updates = history.filter(week).sort(order).unique(keys, keep="last").collect()
        latest  = pl.concat([latest, updates]).unique(keys, keep="last")
        yield latest
        previous = block


# Воскресные остатки оцениваем теми же ценами, процентами и округлением, что и в ETL.
def weekly_stocks(dataset, clock, changes, prices):
    sundays  = clock.filter(pl.col("time").dt.weekday() == 7)
    closes   = sundays.group_by(pl.col("time").dt.date(), "quarter").agg(pl.col("block_number").max()).sort("block_number")
    times    = clock.join(closes.select("block_number"), on="block_number", how="semi")
    reserves = pl.read_parquet(dataset / "reserves.parquet")
    rates    = pl.scan_parquet(dataset / "reserve_rates.parquet")
    balances = sunday_states(changes.select(*POSITION_KEY, "block_number", "scaled"), closes, POSITION_KEY, "block_number")
    indices  = sunday_states(rates, closes, "reserve", ["block_number", "log_index"])
    quotes   = sunday_states(prices.lazy(), closes, "asset", "block_number")
    totals   = []
    for (quarter, block), held, rate, price in zip(closes.select("quarter", "block_number").iter_rows(),
                                                    balances, indices, quotes, strict=True):
        active = held.filter(pl.col("scaled") > 0).with_columns(pl.lit(block, dtype=pl.Int64).alias("state_block"))
        value  = price_positions(active, times, reserves, rate, price)
        # Неизвестная стоимость открытого актива исключает оценку этого адреса на эту дату.
        sums = value.group_by("user").agg(
            pl.col("usd").filter(pl.col("token_kind") == "a").sum().alias("supply_usd"),
            pl.col("usd").filter(pl.col("token_kind") == "variable_debt").sum().alias("debt_usd"),
            pl.col("usd").null_count().alias("unpriced"),
        )
        observed = sums.filter((pl.col("unpriced") == 0) & (pl.col("supply_usd") + pl.col("debt_usd") >= 10))
        totals.append(observed.with_columns(pl.lit(quarter).alias("quarter")))
    return pl.concat(totals).lazy().group_by(KEY).agg(
        pl.len().alias("weeks_seen"),
        pl.col("supply_usd").median().alias("supply_weekly"),
        pl.col("debt_usd").median().alias("debt_weekly"),
    )


# Собираем добровольные операции по вызывающему адресу, сохраняя USD-пропуски отдельно от бездействия.
def quarter_profiles(dataset, quarter, first, last, changes, stocks, prices):
    window = pl.col("block_number").is_between(first, last)

    # Журналы настроек и остатков включают предысторию до начала окна.
    def events(name):
        return pl.scan_parquet(dataset / f"{name}.parquet").filter(window).with_columns(pl.lit(quarter).alias("quarter"))

    priced   = with_oracle_price(events("actions"), prices.lazy())
    actions  = priced.with_columns((pl.col("amount") * pl.col("price_usd")).alias("amount_usd"))
    clicked = actions.group_by(pl.col("caller").alias("user"), "quarter").agg(
        *[(pl.col("event") == event).sum().alias(count) for event, count in zip(ACTIONS, COUNTS)],
        *[pl.col("amount_usd").filter(pl.col("event") == event).sum().alias(volume)
          for event, volume in zip(ACTIONS, VOLUMES)],
        *[((pl.col("event") == event) & ~pl.col("amount_usd").is_finite().fill_null(False))
          .sum().alias(f"missing_{volume}") for event, volume in zip(ACTIONS, VOLUMES)],
        pl.col("time").dt.date().n_unique().alias("active_days"),
        (pl.col("caller") != pl.col("position")).sum().alias("for_others"),
    )

    # Журнал изменений баланса охватывает также получателей переводов между недельными срезами.
    ledger = changes.filter(window).select("user").unique().with_columns(pl.lit(quarter).alias("quarter"))

    # Каждая наблюдаемая роль сохраняет адрес, в том числе когда нет обычных операций и снимков.
    liquidations = events("liquidations")
    flash        = events("flash_loans")
    flags        = events("user_flags").filter(pl.col("event") == "UserEModeSet")
    sources      = (
        (actions, "position", "position_events"),
        (liquidations, "liquidator", "liquidations_done"),
        (liquidations, "position", "liquidations_received"),
        (flash, "initiator", "flash_initiated"),
        (flash, "target", "flash_received"),
        (flags, "position", "emode_changes"),
    )
    frames = [clicked, ledger, stocks.filter(pl.col("quarter") == quarter).lazy()]
    for frame, address, name in sources:
        frames.append(frame.group_by(pl.col(address).alias("user"), "quarter").agg(pl.len().alias(name)))

    # Объединение ключей не теряет специальные роли; нулём обозначаем отсутствие наблюдения.
    data = frames[0]
    for frame in frames[1:]:
        data = data.join(frame, on=KEY, how="full", coalesce=True)
    data = data.filter(pl.col("user") != "0x" + "0" * 40).collect().fill_null(0).sort("quarter", "user")
    data = data.with_columns([
        pl.when(pl.col(f"missing_{volume}") == 0).then(pl.col(volume)).alias(volume) for volume in VOLUMES
    ])
    assert not data.select(KEY).is_duplicated().any()
    return data


# Обрабатываем по одному кварталу, сохраняя глобальную историю для балансов и цен.
def build_profiles(dataset, out):
    clock   = quarter_clock(dataset)
    changes = pl.scan_parquet(dataset / "balance_changes.parquet")
    prices  = pl.read_parquet(dataset / "oracle_prices.parquet")
    stocks  = weekly_stocks(dataset, clock, changes, prices).collect()
    spans   = clock.group_by("quarter").agg(pl.col("block_number").min().alias("first"),
                                            pl.col("block_number").max().alias("last")).sort("quarter")
    results = []
    for quarter, first, last in spans.iter_rows():
        rows = quarter_profiles(dataset, quarter, first, last, changes, stocks, prices)
        results.append(rows)
        print(f"{quarter}: {rows.height} профилей", flush=True)

    # Публикуем готовый файл одним переименованием, в том числе при повторном запуске.
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / out.name
        pl.concat(results).write_parquet(path)
        path.replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA / "processed" / "history", help="Каталог результата etl build")
    parser.add_argument("--out", type=Path, default=OUT / "profiles.parquet")
    args = parser.parse_args()
    build_profiles(args.dataset, args.out)
