"""Журналы балансов, интервалы наблюдения и состояния на исторических блоках."""

import polars as pl

from .decode import RAY
from .sources import ZERO

KEY     = ["user", "token", "token_kind", "reserve"]
ORDER   = ["block_number", "log_index"]
YEAR    = 365 * 24 * 60 * 60
INT_RAW = pl.Int128
GHO     = "0x40d16fc0246ad3160ccc09b8d0d3a2cd28ae6c2f"
# Блоки обновлений контрактов Core. См. AIP 353 и логи конфигуратора 2025-07-03 / 2025-08-07.
V34 = 22_839_362
V35 = 23_088_584


# Округление RayMath к ближайшей целой единице, с сохранением знака изменения.
def ray_div(value, index):
    scaled = (abs(value) * RAY + index // 2) // index
    return scaled if value >= 0 else -scaled


# После v3.5 Mint/Burn описывает разность обычных остатков, округлённых по-разному для aToken и долга.
def modern_balance(previous, principal, index, kind):
    bias = 0 if kind == "a" else RAY - 1
    next_units = (previous * index + bias) // RAY + principal
    if next_units < 0:
        return None
    scaled = ((next_units * RAY + index - 1) // index if kind == "a" else next_units * RAY // index)
    return scaled if (scaled * index + bias) // RAY == next_units else None


# В старом GHO лог сообщает проценты после скидки, а контракт дополнительно уменьшает scaled-долг на скидку.
def old_gho_balance(previous, last_index, principal, index, net_interest):
    nominal      = (previous * index + RAY // 2) // RAY
    last_nominal = (previous * last_index + RAY // 2) // RAY
    discount     = nominal - last_nominal - net_interest
    debt         = nominal - discount
    if principal < 0 and -principal == debt:
        return 0
    return previous + ray_div(principal, index) - ray_div(discount, index)


# Восстанавливаем целые scaled units из сырых слов ABI, без промежуточного Float64.
def ledger(tokens, balances, gho_indices):
    cols = ["block_number", "log_index", "token", "token_kind", "reserve", "event",
            "from_or_caller", "to_or_target", "value_raw", "balance_increase_raw", "index_raw"]
    rows = []
    for block, log, token, kind, asset, event, sender, receiver, value, increase, index in (
        tokens.filter((pl.col("event") != "Transfer") & (pl.col("token_kind") != "stable_debt"))
        .select(cols).iter_rows()
    ):
        if event == "BalanceTransfer":
            updates = ((sender, -int(value), "scaled_transfer"), (receiver, int(value), "scaled_transfer"))
        else:
            principal = (int(value) - int(increase)) if event == "Mint" else -(int(value) + int(increase))
            divisor   = int(index)
            if divisor < RAY:
                raise ValueError(f"Недопустимый индекс токена {token} в блоке {block}")
            user     = receiver if event == "Mint" else sender
            previous = balances.get((user, token), 0)
            method   = "ray_half_up"
            if block >= V35:
                next_balance = modern_balance(previous, principal, divisor, kind)
                # Предшествующий остаток может уже содержать погрешность. Сохраняем её явный признак.
                method = "v35_inverse" if next_balance is not None else "v35_rounding_fallback"
            elif asset == GHO and kind == "variable_debt" and block < V34:
                next_balance = old_gho_balance(previous, gho_indices.get(user, divisor),
                                               principal, divisor, int(increase))
                gho_indices[user] = divisor
                method = "gho_discount"
            else:
                next_balance = None
            delta   = ray_div(principal, divisor) if next_balance is None else next_balance - previous
            updates = ((user, delta, method),)
        for user, delta, method in updates:
            if user is None or user == ZERO:
                continue
            key = (user, token)
            new = balances.get(key, 0) + delta
            if new:
                balances[key] = new
            else:
                balances.pop(key, None)
            rows.append((user, token, kind, asset, block, log, delta, method))
    return pl.DataFrame(rows, schema={
        **dict.fromkeys(KEY, pl.String), **dict.fromkeys(ORDER, pl.Int64), "delta_scaled": INT_RAW,
        "reconstruction": pl.String,
    }, orient="row")


# Обновления одной позиции в одном блоке схлопываем только после накопления баланса.
def balance_changes(deltas):
    return (deltas.group_by(*KEY, "block_number").agg(pl.col("delta_scaled").sum())
            .sort("block_number").with_columns(pl.col("delta_scaled").cum_sum().over(KEY).alias("scaled")))


# Интервалы принадлежат состоянию предыдущего блока: изменение в B действует для решений с B+1.
def exposures(changes):
    toggles = changes.with_columns((pl.col("scaled") > 0).cast(pl.Int64).alias("active"))
    toggles = toggles.with_columns((pl.col("active") - pl.col("active").shift().over(KEY).fill_null(0)).alias("change"))
    totals  = toggles.filter(pl.col("change") != 0).group_by("user", "block_number").agg(pl.col("change").sum())
    totals  = totals.sort("block_number").with_columns(pl.col("change").cum_sum().over("user").alias("count"))
    totals  = totals.with_columns((pl.col("count") > 0).alias("active"))
    toggles = totals.filter(pl.col("active") != pl.col("active").shift().over("user").fill_null(False))
    return (toggles.with_columns(pl.col("block_number").shift(-1).over("user").alias("end_state_block"))
            .filter(pl.col("active")).select("user", pl.col("block_number").alias("start_state_block"), "end_state_block"))


# Сортировка включая log_index делает последний лог блока однозначным.
def asof(left, right, keys, name, *, on="state_block"):
    return left.sort(on).join_asof(right.sort(on, "log_index") if "log_index" in right.columns else right.sort(on),
                                  on=on, by=keys, check_sortedness=False, suffix=name)


# Точные границы для истории, приблизительная денежная оценка только по уже известным ценам.
def value_positions(detail, blocks, reserves, rates, flags, config, prices):
    detail = detail.join(reserves.select(pl.col("asset").alias("reserve"), "decimals", "symbol"),
                         on="reserve", how="left", validate="m:1")
    detail = detail.join(blocks.select(pl.col("block_number").alias("state_block"), pl.col("time").alias("state_time")),
                         on="state_block", how="left", validate="m:1")
    rates = rates.select(pl.col("block_number").alias("state_block"), "reserve", "log_index",
                         pl.col("time").alias("rate_time"), "liquidity_index", "variable_borrow_index",
                         "liquidity_rate", "variable_borrow_rate")
    detail = asof(detail, rates, "reserve", "_rate").drop("log_index")
    dt = (pl.col("state_time") - pl.col("rate_time")).dt.total_seconds()
    r  = pl.col("variable_borrow_rate") / YEAR
    # Доначисляем проценты к границе снимка по формуле третьего порядка.
    borrow = 1 + dt * r + dt * (dt - 1) / 2 * r.pow(2) + dt * (dt - 1) * (dt - 2) / 6 * r.pow(3)
    index  = (pl.when(pl.col("token_kind") == "a")
              .then(pl.col("liquidity_index") * (1 + dt * pl.col("liquidity_rate") / YEAR))
              .otherwise(pl.col("variable_borrow_index") * borrow))
    observed = prices.select(pl.col("asset").alias("reserve"), pl.col("block_number").alias("state_block"),
                             pl.col("block_number").alias("price_block"), "price_usd")
    detail = asof(detail, observed, "reserve", "_price").with_columns(
        (pl.col("state_block") - pl.col("price_block")).alias("price_lag_blocks"),
        (pl.col("scaled").cast(pl.Float64) * index / pl.lit(10.0).pow(pl.col("decimals"))).alias("balance"),
    ).with_columns((pl.col("balance") * pl.col("price_usd")).alias("usd"))

    # Исторические флаги залога и eMode привязываем к той же границе, что и баланс.
    collateral = flags.filter(pl.col("event").is_in(["CollateralEnabled", "CollateralDisabled"])).select(
        pl.col("block_number").alias("state_block"), "log_index", "reserve", pl.col("position").alias("user"),
        (pl.col("event") == "CollateralEnabled").alias("is_collateral"))
    emode = flags.filter(pl.col("event") == "UserEModeSet").select(
        pl.col("block_number").alias("state_block"), "log_index", pl.col("position").alias("user"),
        pl.col("value").cast(pl.Int64).alias("emode"))
    detail = asof(detail, collateral, ["user", "reserve"], "_collateral").drop("log_index")
    detail = asof(detail, emode, "user", "_emode").drop("log_index").with_columns(
        pl.col("emode").fill_null(0), pl.col("is_collateral").fill_null(False))
    lt = config.filter(pl.col("event") == "CollateralConfigurationChanged").select(
        pl.col("block_number").alias("state_block"), "log_index", pl.col("subject").alias("reserve"),
        (pl.col("w1").cast(pl.Float64) / 10_000).alias("lt"))
    cats = config.filter(pl.col("event").is_in(["EModeCategoryAdded", "EModeCategoryDataSet"])).select(
        pl.col("block_number").alias("state_block"), "log_index",
        pl.col("subject").str.slice(-2).str.to_integer(base=16).alias("emode"),
        (pl.col("w1").cast(pl.Float64) / 10_000).alias("emode_lt"))
    legacy = config.filter(pl.col("event") == "EModeAssetCategoryChanged").select(
        pl.col("block_number").alias("state_block"), "log_index", pl.col("subject").alias("reserve"),
        pl.col("w1").cast(pl.Int64).alias("old_emode"))
    modern = config.filter(pl.col("event") == "AssetCollateralInEModeChanged").select(
        pl.col("block_number").alias("state_block"), "log_index", pl.col("subject").alias("reserve"),
        pl.col("w0").cast(pl.Int64).alias("emode"), (pl.col("w1") == "1").alias("in_emode"))
    for table, keys in ((lt, "reserve"), (cats, "emode"), (legacy, "reserve"), (modern, ["reserve", "emode"])):
        detail = asof(detail, table, keys, "_config").drop("log_index")
    first_modern = modern["state_block"].min()
    applicable   = pl.col("old_emode") == pl.col("emode")
    if first_modern is not None:
        applicable = pl.when(pl.col("state_block") >= first_modern).then(pl.col("in_emode")).otherwise(applicable)
    return detail.with_columns(
        pl.when((pl.col("emode") > 0) & applicable.fill_null(False))
        .then(pl.col("emode_lt")).otherwise(pl.col("lt")).alias("liquidation_threshold"),
    )


# Баланс в запросе берём строго на state_block и сохраняем отрицательные остатки для сверки.
def positions_at(queries, changes):
    pairs = changes.select(KEY).unique()
    return asof(queries.join(pairs, on="user"), changes.rename({"block_number": "state_block"}).select(
        *KEY, "state_block", "scaled"), KEY, "_balance").filter(pl.col("scaled").is_not_null() & (pl.col("scaled") != 0))


# Пропуск цены или параметра риска остаётся null. Нулевые позиции известны из журнала.
def account_states(queries, details):
    deposited  = (pl.col("token_kind") == "a") & (pl.col("scaled") > 0)
    collateral = deposited & pl.col("is_collateral")
    debt       = (pl.col("token_kind") == "variable_debt") & (pl.col("scaled") > 0)
    amounts    = details.group_by("user", "state_block").agg(
        pl.col("usd").filter(deposited).sum().alias("supply_usd"),
        pl.col("usd").filter(collateral).sum().alias("collateral_usd"),
        pl.col("usd").filter(debt).sum().alias("debt_usd"),
        (pl.col("usd") * pl.col("liquidation_threshold")).filter(collateral).sum().alias("weighted_collateral_usd"),
        (deposited & pl.col("usd").is_null()).sum().alias("missing_supply"),
        (collateral & pl.col("usd").is_null()).sum().alias("missing_collateral"),
        (debt & pl.col("usd").is_null()).sum().alias("missing_debt"),
        (collateral & pl.col("liquidation_threshold").is_null()).sum().alias("missing_threshold"),
        (pl.col("scaled") < 0).sum().alias("negative_balances"),
        pl.col("emode").first().alias("emode"),
        pl.col("price_lag_blocks").max().alias("max_price_lag_blocks"),
    )
    return queries.join(amounts, on=["user", "state_block"], how="left").with_columns(
        pl.exclude("user", "state_block", "max_price_lag_blocks").fill_null(0),
    ).with_columns(
        pl.when(pl.col("missing_supply") == 0).then("supply_usd").alias("supply_usd"),
        pl.when(pl.col("missing_collateral") == 0).then("collateral_usd").alias("collateral_usd"),
        pl.when(pl.col("missing_debt") == 0).then("debt_usd").alias("debt_usd"),
        pl.when((pl.col("missing_threshold") + pl.col("missing_collateral")) == 0)
        .then("weighted_collateral_usd").alias("weighted_collateral_usd"),
    ).with_columns(pl.when(pl.col("debt_usd") > 0)
                   .then(pl.col("weighted_collateral_usd") / pl.col("debt_usd")).alias("health_factor"))
