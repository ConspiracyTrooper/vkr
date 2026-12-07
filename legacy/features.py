"""Таблица признаков «адрес × окно» для кластеризации пользователей Aave v3 Core.

Окно по умолчанию — квартал (как у Green и др., 2023), можно передать month.
Все признаки считаются только по данным внутри окна, без заглядывания вперёд (кроме «возраста», который берётся до конца окна).
Пример: .venv/bin/python -m legacy.features quarter
Результат: data/interim/legacy/features/address_<окно>.parquet — см. заметку «Признаки для кластеризации».
"""

import sys

import polars as pl

from aave_sim.paths import DATA
from . import LEGACY_DECODED as DEC, LEGACY_INTERIM

OUT = LEGACY_INTERIM / "features"

# Классы активов по символу
STABLE = {"USDC", "USDT", "DAI", "LUSD", "FRAX", "GHO", "crvUSD", "PYUSD", "USDe", "sUSDe", "sDAI", "USDS", "RLUSD",
          "USDtb", "eUSDe", "EURC", "mUSD", "syrupUSDT", "USDG"}
ETH    = {"WETH", "wstETH", "cbETH", "rETH", "weETH", "osETH", "ETHx", "rsETH", "tETH", "ezETH"}
BTC    = {"WBTC", "cbBTC", "tBTC", "LBTC", "eBTC", "FBTC", "BTCb"}


# Класс актива: PT-токены в Core — все на базе стейблкоинов с доходностью (USDe, sUSDe, srUSDe, USDG)
def asset_classes():
    r = pl.read_parquet(DEC / "reserves.parquet").select(pl.col("asset").alias("reserve"), "symbol")
    cls = (pl.when(pl.col("symbol").str.starts_with("PT_") | pl.col("symbol").is_in(list(STABLE))).then(pl.lit("stable"))
             .when(pl.col("symbol").is_in(list(ETH))).then(pl.lit("eth"))
             .when(pl.col("symbol").is_in(list(BTC))).then(pl.lit("btc"))
             .otherwise(pl.lit("other")))
    return r.with_columns(cls.alias("asset_class"))


# Окно по времени
def window_expr(col, window):
    return pl.col(col).dt.truncate("1q" if window == "quarter" else "1mo").dt.date().alias("window")


def activity_features(window, classes):
    a = pl.read_parquet(DEC / "actions_usd.parquet",
                        columns=["time", "event", "position", "caller", "tx_from", "reserve", "amount_usd", "gas_used", "gas_price_gwei", "block_number"])
    # Цена ETH на день — для стоимости газа в долларах
    weth = classes.filter(pl.col("symbol") == "WETH")["reserve"][0]
    eth = (pl.read_parquet(DEC / "oracle_prices.parquet").filter(pl.col("asset") == weth)
             .group_by(pl.col("time").dt.date().alias("day")).agg(pl.col("price_usd").mean().alias("eth_usd")))
    a = a.with_columns(window_expr("time", window), pl.col("time").dt.date().alias("day")).join(eth, on="day", how="left")
    a = a.with_columns((pl.col("gas_used") * pl.col("gas_price_gwei") * 1e-9 * pl.col("eth_usd")).alias("gas_usd"))
    a = a.join(classes.select("reserve", "asset_class"), on="reserve", how="left")

    ev = lambda e: pl.col("event") == e
    f = a.group_by("position", "window").agg(
        *[ev(e).sum().alias(f"n_{e.lower()}") for e in ("Supply", "Withdraw", "Borrow", "Repay")],
        *[pl.col("amount_usd").filter(ev(e)).sum().alias(f"usd_{e.lower()}") for e in ("Supply", "Withdraw", "Borrow", "Repay")],
        pl.len().alias("n_actions"),
        pl.col("day").n_unique().alias("active_days"),
        pl.col("reserve").n_unique().alias("n_assets_used"),
        (pl.col("caller") != pl.col("tx_from")).mean().alias("share_via_contract"),       # действие вызвано не подписантом транзакции
        (pl.col("caller") != pl.col("position")).mean().alias("share_on_behalf"),         # действие сделано другим адресом в пользу позиции
        pl.col("tx_from").n_unique().alias("n_signers"),
        (pl.col("gas_usd") / pl.col("amount_usd")).filter(pl.col("amount_usd") > 0).median().alias("gas_to_amount"),
        pl.col("gas_price_gwei").median().alias("gas_price_gwei_med"),
        pl.when(ev("Borrow").any()).then(pl.col("amount_usd").filter(ev("Borrow") & (pl.col("asset_class") == "stable")).sum()
         / pl.col("amount_usd").filter(ev("Borrow")).sum()).alias("share_borrow_stable"),
        # Активность в стресс-окнах: доля действий за ±2 дня от стресс-дней
        pl.col("day").is_in(stress_days()).mean().alias("share_actions_in_stress"),
    ).rename({"position": "user"})
    return f


# Стресс-дни ±2 дня — из той же сетки, что цены и снимки
def stress_days():
    from datetime import date, timedelta
    from .fetch_oracle_prices import STRESS_DAYS
    return [date.fromisoformat(s) + timedelta(days=k) for s in STRESS_DAYS for k in range(-2, 3)]


def liquidation_features(window):
    l = pl.read_parquet(DEC / "liquidations_usd.parquet", columns=["time", "position", "liquidator", "debt_to_cover_usd"])
    l = l.with_columns(window_expr("time", window))
    got = l.group_by(pl.col("position").alias("user"), "window").agg(
        pl.len().alias("n_liquidated"), pl.col("debt_to_cover_usd").sum().alias("usd_liquidated"))
    did = l.group_by(pl.col("liquidator").alias("user"), "window").agg(
        pl.len().alias("n_liquidations_performed"), pl.col("debt_to_cover_usd").sum().alias("usd_liquidations_performed"))
    fl = pl.read_parquet(DEC / "flash_loans.parquet", columns=["time", "initiator"]).with_columns(window_expr("time", window))
    fl = fl.group_by(pl.col("initiator").alias("user"), "window").agg(pl.len().alias("n_flash_loans"))
    return got, did, fl


def position_features(window, classes):
    s = pl.read_parquet(DEC / "positions_snapshots.parquet").with_columns(window_expr("date", window))
    HF_CAP = 10                                    # выше — практически без риска ликвидации
    s = s.with_columns(
        pl.when((pl.col("debt_usd") > 0) & (pl.col("collateral_usd") > 0)).then(pl.col("debt_usd") / pl.col("collateral_usd")).clip(upper_bound=2).alias("ltv_used"),   # >1 — долг больше залога
        pl.col("health_factor").clip(upper_bound=HF_CAP).alias("health_factor"),
    )
    f = s.group_by("user", "window").agg(
        pl.col("supply_usd").mean().alias("supply_usd_mean"),
        pl.col("supply_usd").max().alias("supply_usd_max"),
        pl.col("debt_usd").mean().alias("debt_usd_mean"),
        pl.col("debt_usd").max().alias("debt_usd_max"),
        (pl.col("debt_usd") > 0).mean().alias("share_snapshots_with_debt"),
        pl.col("ltv_used").median().alias("ltv_used_med"),
        pl.col("health_factor").filter(pl.col("debt_usd") > 0).median().alias("hf_med"),
        pl.col("health_factor").filter(pl.col("debt_usd") > 0).min().alias("hf_min"),
        (pl.col("emode") > 0).mean().alias("share_emode"),
        ((pl.col("debt_usd") > 0) & (pl.col("collateral_usd") == 0)).any().alias("debt_without_collateral"),   # долг без включённого залога — аномалия
        pl.len().alias("n_snapshots"),
    )
    # Состав позиции по классам активов (из детализации снимков)
    d = pl.read_parquet(DEC / "positions_snapshots_detail.parquet", columns=["date", "user", "reserve", "token_kind", "usd"])
    d = d.with_columns(window_expr("date", window)).join(classes.select("reserve", "asset_class"), on="reserve", how="left")
    side = pl.when(pl.col("token_kind") == "a").then(pl.lit("supply")).otherwise(pl.lit("debt"))
    comp = d.with_columns(side.alias("side")).group_by("user", "window", "side", "asset_class").agg(pl.col("usd").sum())
    comp = comp.with_columns((pl.col("usd") / pl.col("usd").sum().over("user", "window", "side")).alias("share"))
    comp = comp.pivot(on=["side", "asset_class"], index=["user", "window"], values="share").fill_null(0)
    comp = comp.rename({c: "share_" + c.replace("{", "").replace("}", "").replace('"', "").replace(",", "_") for c in comp.columns if c not in ("user", "window")})
    return f.join(comp, on=["user", "window"], how="left")


def main(window):
    OUT.mkdir(parents=True, exist_ok=True)
    classes = asset_classes()
    act = activity_features(window, classes)
    pos = position_features(window, classes)
    got, did, fl = liquidation_features(window)

    f = act.join(pos, on=["user", "window"], how="full", coalesce=True)
    for extra in (got, did, fl):
        f = f.join(extra, on=["user", "window"], how="left")

    # Возраст и «новичок»: по первому действию адреса за всю историю до конца окна
    first = pl.read_parquet(DEC / "balances_ledger.parquet", columns=["user", "time"]).group_by("user").agg(pl.col("time").min().dt.date().alias("first_day"))
    f = f.join(first, on="user", how="left").with_columns(
        (pl.col("first_day") >= pl.col("window")).alias("is_new"),
        (pl.col("window").dt.offset_by("1q" if window == "quarter" else "1mo") - pl.col("first_day")).dt.total_days().alias("age_days"),
    ).drop("first_day")

    # Метки из открытых баз (подсказка, не истина) и тип адреса, если уже посчитан
    labels = pl.read_csv(DATA / "external" / "labels" / "eth_labels_accounts.csv", infer_schema_length=0).filter(pl.col("chainId") == "1")
    labels = labels.group_by(pl.col("address").str.to_lowercase().alias("user")).agg(pl.col("label").unique().str.join("|").alias("label"))
    f = f.join(labels, on="user", how="left")
    types = LEGACY_INTERIM / "address_types.parquet"
    if types.exists():
        f = f.join(pl.read_parquet(types).select(pl.col("address").alias("user"), pl.col("kind").alias("address_kind")), on="user", how="left")

    # Счётчики, которых нет в окне, — нули; доли и медианы оставляем пустыми (не было событий — не значит ноль)
    counts = [c for c in f.columns if c.startswith(("n_", "usd_"))] + ["active_days"]   # n_snapshots = 0 — адрес действовал, но позиция была пылью
    f = f.with_columns([pl.col(c).fill_null(0) for c in counts])
    f = f.with_columns(pl.col("share_borrow_stable").fill_nan(None))   # займы без цены дают 0/0
    f = f.sort("window", "user")
    f.write_parquet(OUT / f"address_{window}.parquet")
    print(f.shape)
    print(f.group_by("window").len().sort("window"))
    return f


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "quarter")
