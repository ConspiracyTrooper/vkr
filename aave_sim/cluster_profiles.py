"""Квартальные профили адресов Aave Core по наблюдаемым ролям и воскресным срезам."""

from datetime import date

import polars as pl

from aave_sim.paths import DATA, LEGACY_DECODED

OUT     = DATA / "processed" / "clustering"
ACTIONS = ("Supply", "Withdraw", "Borrow", "Repay")
COUNTS  = [f"n_{event.lower()}" for event in ACTIONS]
VOLUMES = [f"usd_{event.lower()}" for event in ACTIONS]
KEY     = ["user", "quarter"]


# Сканируем нужные столбцы и оставляем только завершённые кварталы локальной выгрузки.
def source(name, day="time"):
    return (
        pl.scan_parquet(LEGACY_DECODED / f"{name}.parquet")
        .filter(pl.col(day).dt.date() < date(2026, 10, 1))
        .with_columns(pl.col(day).dt.truncate("1q").dt.date().alias("quarter"))
    )


# Собираем добровольные операции по вызывающему адресу, сохраняя USD-пропуски отдельно от бездействия.
def build_profiles():
    actions = source("actions_usd")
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
    ledger = source("balances_ledger").select(*KEY).unique()
    weekly = source("positions_snapshots", "date").filter(pl.col("date").dt.weekday() == 7)
    stocks = weekly.group_by(KEY).agg(
        pl.len().alias("weeks_seen"),
        pl.col("supply_usd").median().alias("supply_weekly"),
        pl.col("debt_usd").median().alias("debt_weekly"),
    )

    # Каждая наблюдаемая роль сохраняет адрес, в том числе когда нет обычных операций и снимков.
    liquidations = source("liquidations_usd")
    flash        = source("flash_loans")
    flags        = source("user_flags").filter(pl.col("event") == "UserEModeSet")
    sources      = (
        (actions, "position", "position_events"),
        (liquidations, "liquidator", "liquidations_done"),
        (liquidations, "position", "liquidations_received"),
        (flash, "initiator", "flash_initiated"),
        (flash, "target", "flash_received"),
        (flags, "position", "emode_changes"),
    )
    frames = [clicked, ledger, stocks]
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
    assert data["quarter"].max() == date(2026, 7, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    data.write_parquet(OUT / "profiles.parquet")
    print(data.group_by("quarter").len().sort("quarter"))


if __name__ == "__main__":
    build_profiles()
