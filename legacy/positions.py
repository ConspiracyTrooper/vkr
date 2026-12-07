"""Восстановление позиций Aave v3 Core.

Шаг 1 (ledger): журнал «масштабированных» балансов каждого адреса по каждому токену из событий Mint / Burn / BalanceTransfer.
В Aave баланс депозита и долга хранится в масштабированном виде: scaled = amount / index, а текущий баланс = scaled × index,
где index — накопленный множитель процентов (liquidityIndex для депозита, variableBorrowIndex для долга).
Шаг 2 (check): сверка суммы масштабированных балансов с scaledTotalSupply() токенов в последнем блоке выгрузки (архивный узел).

Пример: .venv/bin/python -m legacy.positions ledger
        .venv/bin/python -m legacy.positions check
"""

import json
import sys
import urllib.request

import polars as pl

from aave_sim.paths import RAW
from . import LEGACY_DECODED as DEC
from .fetch_oracle_prices import NODES, SSL_CTX


# Изменение масштабированного баланса по каждому событию токена (в сырых единицах токена)
#   Mint:  value = amount + balanceIncrease  → +amount/index = (value − bi)/index
#          (Aave эмитит Mint и когда погашение/вывод меньше начисленных процентов: тогда value = bi − amount, формула та же)
#   Burn:  value = amount − balanceIncrease  → −amount/index = −(value + bi)/index
#   BalanceTransfer: value уже масштабирован → −value у отправителя, +value у получателя
def build_ledger():
    t = pl.read_parquet(DEC / "token_events.parquet",
                        columns=["block_number", "log_index", "time", "event", "token", "token_kind", "reserve",
                                 "from_or_caller", "to_or_target", "value_raw", "balance_increase", "index"])
    t = t.filter(pl.col("event") != "Transfer").with_columns(
        pl.col("value_raw").cast(pl.Float64).alias("v"),
        pl.col("balance_increase").cast(pl.Float64).fill_null(0).alias("bi"),
    )
    mint = t.filter(pl.col("event") == "Mint").select(
        "block_number", "log_index", "time", "token", "token_kind", "reserve",
        pl.col("to_or_target").alias("user"), ((pl.col("v") - pl.col("bi")) / pl.col("index")).alias("d_scaled"))
    burn = t.filter(pl.col("event") == "Burn").select(
        "block_number", "log_index", "time", "token", "token_kind", "reserve",
        pl.col("from_or_caller").alias("user"), (-(pl.col("v") + pl.col("bi")) / pl.col("index")).alias("d_scaled"))
    bt = t.filter(pl.col("event") == "BalanceTransfer")
    bt_from = bt.select("block_number", "log_index", "time", "token", "token_kind", "reserve",
                        pl.col("from_or_caller").alias("user"), (-pl.col("v")).alias("d_scaled"))
    bt_to = bt.select("block_number", "log_index", "time", "token", "token_kind", "reserve",
                      pl.col("to_or_target").alias("user"), pl.col("v").alias("d_scaled"))

    # Накопленный баланс после каждого события по паре (адрес, токен)
    led = pl.concat([mint, burn, bt_from, bt_to]).sort("block_number", "log_index")
    led = led.with_columns(pl.col("d_scaled").cum_sum().over("user", "token").alias("scaled"))
    reserves = pl.read_parquet(DEC / "reserves.parquet").select(pl.col("asset").alias("reserve"), "decimals")
    led = led.join(reserves, on="reserve", how="left")
    led.write_parquet(DEC / "balances_ledger.parquet")
    print("строк журнала:", led.height, "| пар адрес×токен:", led.select("user", "token").n_unique())
    return led


# scaledTotalSupply() каждого токена в заданном блоке через архивный узел
def scaled_total_supply(tokens, block):
    reqs = [{"jsonrpc": "2.0", "id": i, "method": "eth_call",
             "params": [{"to": tok, "data": "0xb1bf962d"}, hex(block)]} for i, tok in enumerate(tokens)]   # scaledTotalSupply()
    out = []
    for k in range(0, len(reqs), 50):
        body = json.dumps(reqs[k:k + 50]).encode()
        req = urllib.request.Request(NODES[0], body, {"content-type": "application/json", "user-agent": "diploma-research"})
        res = sorted(json.load(urllib.request.urlopen(req, timeout=120, context=SSL_CTX)), key=lambda r: r["id"])
        out += [int(r["result"], 16) if r.get("result") not in (None, "0x") else None for r in res]
    return out


def check():
    led = pl.read_parquet(DEC / "balances_ledger.parquet")
    last_block = int(led["block_number"].max())
    ours = led.group_by("token", "token_kind", "reserve", "decimals").agg(pl.col("d_scaled").sum().alias("ours"))
    ours = ours.filter(pl.col("token_kind") != "stable_debt")
    chain = scaled_total_supply(ours["token"].to_list(), last_block)
    ours = ours.with_columns(pl.Series("chain", chain, dtype=pl.Float64))
    ours = ours.with_columns(((pl.col("ours") - pl.col("chain")).abs() / pl.col("chain").clip(lower_bound=1)).alias("rel_err"))
    reserves = pl.read_parquet(DEC / "reserves.parquet").select(pl.col("asset").alias("reserve"), "symbol")
    ours = ours.join(reserves, on="reserve").sort("rel_err", descending=True)
    ours.write_parquet(DEC / "ledger_check.parquet")
    print("блок сверки:", last_block)
    print(ours.select("symbol", "token_kind", (pl.col("ours") / pl.lit(10.0).pow(pl.col("decimals"))).round(2).alias("ours"),
                      (pl.col("chain") / pl.lit(10.0).pow(pl.col("decimals"))).round(2).alias("chain"), "rel_err").head(15))
    print("токенов с ошибкой < 1e-6:", (ours["rel_err"] < 1e-6).sum(), "из", ours.height)



# ---------- Шаг 3: фактор здоровья ----------

# Параметры риска во времени: порог ликвидации актива, eMode-категории, принадлежность актива категории
def risk_params():
    c = pl.read_parquet(DEC / "config_events.parquet")
    lt = c.filter(pl.col("event") == "CollateralConfigurationChanged").select(
        "block_number", pl.col("subject").alias("reserve"), (pl.col("w1").cast(pl.Float64) / 1e4).alias("lt"))
    cat = c.filter(pl.col("event") == "EModeCategoryAdded").select(
        "block_number", pl.col("subject").str.slice(-2).str.to_integer(base=16).alias("emode"),
        (pl.col("w1").cast(pl.Float64) / 1e4).alias("emode_lt"))
    # v3.0–3.1: у актива одна категория; v3.2+: актив может быть залогом в нескольких категориях
    old = c.filter(pl.col("event") == "EModeAssetCategoryChanged").select(
        "block_number", pl.col("subject").alias("reserve"), pl.col("w1").cast(pl.Int64).alias("emode"), pl.lit(True).alias("in_emode"))
    new = c.filter(pl.col("event") == "AssetCollateralInEModeChanged").select(
        "block_number", pl.col("subject").alias("reserve"), pl.col("w0").cast(pl.Int64).alias("emode"), (pl.col("w1") == "1").alias("in_emode"))
    v32 = int(new["block_number"].min())
    old = old.filter(pl.col("block_number") < v32)
    return lt, cat, old, new, v32


# Позиции и фактор здоровья для набора запросов (user, block, price_block):
# балансы — на конец блока block (включительно), цены — на конец price_block, индексы — последние до price_block
def state_at(q):
    led = pl.read_parquet(DEC / "balances_ledger.parquet").filter(pl.col("user").is_in(q["user"].unique().implode()))
    rates = pl.read_parquet(DEC / "reserve_rates.parquet", columns=["block_number", "reserve", "liquidity_index", "variable_borrow_index"])
    prices = pl.read_parquet(DEC / "oracle_prices.parquet", columns=["block_number", "asset", "price_usd"]).rename({"asset": "reserve"})
    flags = pl.read_parquet(DEC / "user_flags.parquet", columns=["block_number", "log_index", "event", "reserve", "position", "value"])
    lt, cat, old, new, v32 = risk_params()

    # Все токены, которые когда-либо были у адреса, × запросы → баланс на момент запроса
    pairs = led.select("user", "token", "token_kind", "reserve", "decimals").unique()
    x = q.join(pairs, on="user").filter(pl.col("token_kind") != "stable_debt").sort("block")
    x = x.join_asof(led.select("user", "token", pl.col("block_number").alias("block"), "scaled").sort("block"),
                    on="block", by=["user", "token"], strategy="backward").filter(pl.col("scaled").fill_null(0) > 0.5)
    # Индекс процентов и цена
    x = x.sort("price_block").join_asof(rates.rename({"block_number": "price_block"}).sort("price_block"), on="price_block", by="reserve", strategy="backward")
    x = x.join_asof(prices.rename({"block_number": "price_block"}).sort("price_block"), on="price_block", by="reserve", strategy="backward")
    x = x.with_columns(
        (pl.col("scaled") * pl.when(pl.col("token_kind") == "a").then(pl.col("liquidity_index")).otherwise(pl.col("variable_borrow_index"))
         / pl.lit(10.0).pow(pl.col("decimals")) * pl.col("price_usd")).alias("usd"))

    # Включён ли актив как залог у адреса (последнее событие до момента запроса)
    cf = flags.filter(pl.col("event").is_in(["CollateralEnabled", "CollateralDisabled"])).select(
        pl.col("position").alias("user"), "reserve", pl.col("block_number").alias("block"), (pl.col("event") == "CollateralEnabled").alias("is_collateral"))
    x = x.sort("block").join_asof(cf.sort("block"), on="block", by=["user", "reserve"], strategy="backward")
    # eMode адреса
    em = flags.filter(pl.col("event") == "UserEModeSet").select(pl.col("position").alias("user"), pl.col("block_number").alias("block"), pl.col("value").alias("user_emode"))
    x = x.join_asof(em.sort("block"), on="block", by="user", strategy="backward").with_columns(pl.col("user_emode").fill_null(0))
    # Порог ликвидации: обычный или eMode
    x = x.join_asof(lt.rename({"block_number": "block"}).sort("block"), on="block", by="reserve", strategy="backward")
    x = x.join_asof(cat.rename({"block_number": "block", "emode": "user_emode"}).sort("block"), on="block", by="user_emode", strategy="backward")
    oa = old.select(pl.col("block_number").alias("block"), "reserve", pl.col("emode").alias("asset_emode_old")).sort("block")
    x = x.join_asof(oa, on="block", by="reserve", strategy="backward")
    na = new.rename({"block_number": "block", "emode": "user_emode", "in_emode": "in_emode_new"}).sort("block")
    x = x.join_asof(na, on="block", by=["reserve", "user_emode"], strategy="backward")
    in_cat = pl.when(pl.col("block") < v32).then(pl.col("asset_emode_old") == pl.col("user_emode")).otherwise(pl.col("in_emode_new").fill_null(False))
    x = x.with_columns(pl.when((pl.col("user_emode") > 0) & in_cat.fill_null(False)).then(pl.col("emode_lt")).otherwise(pl.col("lt")).alias("lt_eff"))

    # Агрегат по запросу
    is_a = pl.col("token_kind") == "a"
    agg = x.group_by(q.columns).agg(
        pl.col("usd").filter(is_a).sum().alias("supply_usd"),
        pl.col("usd").filter(is_a & pl.col("is_collateral").fill_null(False)).sum().alias("collateral_usd"),
        (pl.col("usd") * pl.col("lt_eff")).filter(is_a & pl.col("is_collateral").fill_null(False)).sum().alias("weighted_collateral_usd"),
        pl.col("usd").filter(~is_a).sum().alias("debt_usd"),
        pl.col("user_emode").first().alias("emode"),
        pl.col("usd").is_null().sum().alias("n_unpriced"),
    ).with_columns((pl.col("weighted_collateral_usd") / pl.col("debt_usd")).alias("health_factor"))
    return x, agg


# Проверка: фактор здоровья перед каждой ликвидацией должен быть < 1
def check_hf():
    liq = pl.read_parquet(DEC / "liquidations_usd.parquet", columns=["block_number", "log_index", "position", "debt_to_cover_usd"])
    q = liq.select(pl.col("position").alias("user"), (pl.col("block_number") - 1).alias("block"), pl.col("block_number").alias("price_block")).unique()
    _, agg = state_at(q)
    agg.write_parquet(DEC / "hf_before_liquidation.parquet")
    hf = agg["health_factor"]
    print("ликвидаций-запросов:", q.height, "| посчитано:", agg.height)
    print("доля HF < 1:", (hf < 1).mean(), "| < 1.01:", (hf < 1.01).mean(), "| медиана HF:", hf.median())
    print(agg.select(pl.col("health_factor").quantile(q).alias(f"q{q}") for q in (0.01, 0.1, 0.5, 0.9, 0.99)))


# ---------- Шаг 4: снимки позиций ----------

DUST_USD = 10                                     # позиции дешевле — пыль, не сохраняем


# Даты снимков: каждое воскресенье + каждый день в окнах стресс-эпизодов (±2 дня)
def snapshot_dates():
    from datetime import date, timedelta
    from .fetch_oracle_prices import STRESS_DAYS
    days = set()
    d = date(2023, 1, 29)
    while d <= date(2026, 11, 7):
        days.add(d)
        d += timedelta(days=7)
    for s in STRESS_DAYS:
        c = date.fromisoformat(s)
        days |= {c + timedelta(days=k) for k in range(-2, 3)}
    return sorted(days)


# Активные адреса на конец каждого дня (есть хоть один ненулевой баланс)
def active_users(dates):
    led = pl.read_parquet(DEC / "balances_ledger.parquet", columns=["user", "token", "time", "scaled"])
    led = led.with_columns(pl.col("time").dt.date().alias("d")).sort("time")
    day = led.group_by("user", "token", "d").agg(pl.col("scaled").last()).sort("d")
    day = day.with_columns(pl.col("d").shift(-1).over("user", "token").fill_null(pl.date(2100, 1, 1)).alias("d_next"))
    day = day.filter(pl.col("scaled") > 0.5)
    want = pl.DataFrame({"date": dates})
    # Пара активна в дату t, если d <= t < d_next
    out = want.join(day.select("user", "d", "d_next"), how="cross").filter((pl.col("d") <= pl.col("date")) & (pl.col("date") < pl.col("d_next")))
    return out.select("date", "user").unique()


def snapshots():
    dates = snapshot_dates()
    blocks = pl.read_parquet(RAW / "blocks" / "blocks.parquet", columns=["number", "timestamp"]).select(
        "number", pl.from_epoch(pl.col("timestamp").bin.encode("hex").str.to_integer(base=16)).dt.date().alias("date"))
    day_end = blocks.group_by("date").agg(pl.col("number").max().alias("block"))
    out_agg, out_det = [], []
    for k in range(0, len(dates), 4):
        part = dates[k:k + 4]
        q = active_users(part).join(day_end, on="date").with_columns(pl.col("block").alias("price_block"))
        det, agg = state_at(q)
        agg = agg.filter(pl.col("supply_usd") + pl.col("debt_usd") >= DUST_USD)
        det = det.join(agg.select("user", "date"), on=["user", "date"]).select(
            "date", "user", "reserve", "token_kind", "usd", "is_collateral", "lt_eff")
        out_agg.append(agg)
        out_det.append(det)
        print(part[0], "–", part[-1], "адресов:", agg.height, flush=True)
    pl.concat(out_agg).sort("date", "user").write_parquet(DEC / "positions_snapshots.parquet")
    pl.concat(out_det).sort("date", "user").write_parquet(DEC / "positions_snapshots_detail.parquet")


if __name__ == "__main__":
    {"ledger": build_ledger, "check": check, "hf": check_hf, "snapshots": snapshots}[sys.argv[1]]()
