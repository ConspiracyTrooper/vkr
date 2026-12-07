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
V36 = 24_247_927
USD_UNIT = 10 ** 8
WAD      = 10 ** 18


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


# Для каждого резерва берём последнюю известную цену на заданном блоке.
def with_oracle_price(rows, prices, *, block="block_number"):
    observed = prices.select(pl.col("asset").alias("reserve"), pl.col("block_number").alias(block),
                             pl.col("block_number").alias("price_block"), "price_usd")
    return rows.sort(block).join_asof(observed.sort(block), on=block, by="reserve", check_sortedness=False)


# Последний режим кошелька сохраняется и после закрытия всех позиций.
def user_modes(queries, flags):
    modes = flags.filter(pl.col("event") == "UserEModeSet").select(
        pl.col("block_number").alias("state_block"), "log_index", pl.col("position").alias("user"),
        pl.col("value").cast(pl.Int64).alias("emode"))
    return asof(queries, modes, "user", "_mode").drop("log_index").with_columns(pl.col("emode").fill_null(0))


# Умножение в единицах ray с округлением половины вверх.
def ray_mul(left, right):
    return (left * right + RAY // 2) // RAY


# Доначисляем индекс на конец блока и округляем баланс в минимальных единицах токена.
def token_units(scaled, kind, block, seconds, index_raw, rate_raw):
    if seconds is None or index_raw is None or rate_raw is None:
        return None
    rate   = int(rate_raw)
    growth = rate * seconds // YEAR
    if kind != "a" and seconds:
        if block < V34:
            square = ray_mul(rate, rate) // YEAR ** 2
            cube   = ray_mul(square, rate) // YEAR
            growth += seconds * (seconds - 1) * square // 2
            growth += seconds * (seconds - 1) * max(0, seconds - 2) * cube // 6
        else:
            growth += ray_mul(growth, growth // 2 + ray_mul(growth, growth // 6))
    index = ray_mul(int(index_raw), RAY + growth)
    bias  = RAY // 2 if block < V35 else (0 if kind == "a" else RAY - 1)
    return (scaled * index + bias) // RAY


# Порог, долг и залог передаются целыми числами в единицах оракула. Результат хранится в wad.
def health_wad(block, collateral, debt, weighted):
    if not debt or collateral is None or weighted is None:
        return None
    if block < V35:
        average  = weighted // collateral if collateral else 0
        adjusted = (collateral * average + 5_000) // 10_000
        return str((adjusted * WAD + debt // 2) // debt)
    return str(((weighted * WAD + debt // 2) // debt) // 10_000)


# Точные границы для истории, приблизительная денежная оценка только по уже известным ценам.
def price_positions(detail, blocks, reserves, rates, prices):
    detail = detail.join(reserves.select(pl.col("asset").alias("reserve"), "decimals", "symbol"),
                         on="reserve", how="left", validate="m:1")
    detail = detail.join(blocks.select(pl.col("block_number").alias("state_block"), pl.col("time").alias("state_time")),
                         on="state_block", how="left", validate="m:1")
    rates = rates.select(pl.col("block_number").alias("state_block"), "reserve", "log_index",
                         pl.col("time").alias("rate_time"), "liquidity_index", "variable_borrow_index",
                         "liquidity_rate", "variable_borrow_rate", "liquidity_index_raw", "variable_borrow_index_raw",
                         "liquidity_rate_raw", "variable_borrow_rate_raw")
    detail = asof(detail, rates, "reserve", "_rate").drop("log_index")
    dt = (pl.col("state_time") - pl.col("rate_time")).dt.total_seconds()
    detail = with_oracle_price(detail, prices, block="state_block")
    supply = pl.col("token_kind") == "a"
    inputs = detail.select("scaled", "token_kind", "state_block", dt.alias("seconds"),
                           pl.when(supply).then("liquidity_index_raw").otherwise("variable_borrow_index_raw"),
                           pl.when(supply).then("liquidity_rate_raw").otherwise("variable_borrow_rate_raw"))
    units  = pl.Series("balance_raw", [token_units(*r) for r in inputs.iter_rows()], dtype=INT_RAW)
    scale  = pl.lit(10, dtype=INT_RAW).pow(pl.col("decimals"))
    detail = detail.with_columns(units,
        (pl.col("state_block") - pl.col("price_block")).alias("price_lag_blocks"),
    ).with_columns((pl.col("balance_raw") / scale).alias("balance"))
    # С v3.5 протокол округляет стоимость долга вверх, стоимость залога округляет вниз.
    price = (pl.col("price_usd") * USD_UNIT).round().cast(INT_RAW)
    bias  = pl.when(~supply & (pl.col("state_block") >= V35)).then(scale - 1).otherwise(0)
    detail = detail.with_columns(((pl.col("balance_raw") * price + bias) // scale).alias("usd_base"))
    return detail.with_columns((pl.col("usd_base") / USD_UNIT).alias("usd"))



# Залог и eMode берём на ту же границу блока, что и денежную оценку.
def value_positions(detail, blocks, reserves, rates, flags, config, prices):
    detail = price_positions(detail, blocks, reserves, rates, prices)
    collateral = flags.filter(pl.col("event").is_in(["CollateralEnabled", "CollateralDisabled"])).select(
        pl.col("block_number").alias("state_block"), "log_index", "reserve", pl.col("position").alias("user"),
        (pl.col("event") == "CollateralEnabled").alias("is_collateral"))
    detail = asof(detail, collateral, ["user", "reserve"], "_collateral").drop("log_index").with_columns(
        pl.col("is_collateral").fill_null(False))
    lt = config.filter(pl.col("event").is_in(["ReserveInitialized", "CollateralConfigurationChanged"])).select(
        pl.col("block_number").alias("state_block"), "log_index", pl.col("subject").alias("reserve"),
        (pl.when(pl.col("event") == "ReserveInitialized").then(0)
         .otherwise(pl.col("w1").cast(pl.Float64)) / 10_000).alias("lt"))
    cats = config.filter(pl.col("event").is_in(["EModeCategoryAdded", "EModeCategoryDataSet"])).select(
        pl.col("block_number").alias("state_block"), "log_index",
        pl.col("subject").str.slice(-2).str.to_integer(base=16).alias("emode"),
        (pl.col("w1").cast(pl.Float64) / 10_000).alias("emode_lt"))
    old_categories = config.filter(pl.col("event") == "EModeAssetCategoryChanged").select(
        pl.col("block_number").alias("state_block"), "log_index", pl.col("subject").alias("reserve"),
        pl.col("w1").cast(pl.Int64).alias("old_emode"))
    modern = config.filter(pl.col("event") == "AssetCollateralInEModeChanged").select(
        pl.col("block_number").alias("state_block"), "log_index", pl.col("subject").alias("reserve"),
        pl.col("w0").cast(pl.Int64).alias("emode"), (pl.col("w1") == "1").alias("in_emode"))
    for table, keys in ((lt, "reserve"), (cats, "emode"), (old_categories, "reserve"), (modern, ["reserve", "emode"])):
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
    # До v3.6 нулевой базовый порог исключает резерв даже при установленном пользовательском флаге.
    collateral = deposited & pl.col("is_collateral") & ((pl.col("state_block") >= V36) | (pl.col("lt") != 0).fill_null(True))
    debt       = (pl.col("token_kind") == "variable_debt") & (pl.col("scaled") > 0)
    amounts    = details.group_by("user", "state_block").agg(
        pl.col("usd").filter(deposited).sum().alias("supply_usd"),
        pl.col("usd").filter(collateral).sum().alias("collateral_usd"),
        pl.col("usd").filter(debt).sum().alias("debt_usd"),
        pl.col("usd_base").filter(collateral).sum().alias("collateral_base"),
        pl.col("usd_base").filter(debt).sum().alias("debt_base"),
        (pl.col("usd_base") * (pl.col("liquidation_threshold") * 10_000).round().cast(INT_RAW))
        .filter(collateral).sum().alias("weighted_base_bps"),
        (deposited & pl.col("usd").is_null()).sum().alias("missing_supply"),
        (collateral & pl.col("usd").is_null()).sum().alias("missing_collateral"),
        (debt & pl.col("usd").is_null()).sum().alias("missing_debt"),
        (collateral & pl.col("liquidation_threshold").is_null()).sum().alias("missing_threshold"),
        (pl.col("scaled") < 0).sum().alias("negative_balances"),
        pl.col("price_lag_blocks").max().alias("max_price_lag_blocks"),
    )
    accounts = queries.join(amounts, on=["user", "state_block"], how="left").with_columns(
        pl.exclude("user", "state_block", "max_price_lag_blocks").fill_null(0),
    ).with_columns(
        pl.when(pl.col("missing_supply") == 0).then("supply_usd").alias("supply_usd"),
        pl.when(pl.col("missing_collateral") == 0).then("collateral_usd").alias("collateral_usd"),
        pl.when(pl.col("missing_debt") == 0).then("debt_usd").alias("debt_usd"),
        pl.when((pl.col("missing_threshold") + pl.col("missing_collateral")) == 0)
        .then("weighted_base_bps").alias("weighted_base_bps"),
        pl.when(pl.col("missing_debt") == 0).then("debt_base").alias("debt_base"),
    )
    inputs = accounts.select("state_block", "collateral_base", "debt_base", "weighted_base_bps")
    exact  = pl.Series("health_factor_wad", [health_wad(*row) for row in inputs.iter_rows()], dtype=pl.String)
    return accounts.with_columns(exact).with_columns(
        (pl.col("weighted_base_bps") / (USD_UNIT * 10_000)).alias("weighted_collateral_usd"),
        (pl.col("health_factor_wad").cast(pl.Float64) / WAD).alias("health_factor"),
    ).drop("collateral_base", "debt_base", "weighted_base_bps")
