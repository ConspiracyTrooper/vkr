"""Декодирование ABI логов пула, токенов и конфигуратора Aave v3 Core."""

import polars as pl
from hypersync import signature_to_topic0

RAY = 10 ** 27                                   # масштаб ставок и индексов Aave


# ---------- служебные функции ----------

# topic0 по сигнатуре события
def topic(sig):
    return bytes.fromhex(signature_to_topic0(sig)[2:])


# Адрес из 32-байтовой темы или слова data
def addr(b):
    return None if b is None else "0x" + b[-20:].hex()


# i-е 32-байтовое слово data как целое
def word(data, i):
    return int.from_bytes(data[32 * i:32 * i + 32], "big")


# Общие столбцы любого события
def base_cols(df):
    out = {
        "time":         df["time"].to_list(),
        "block_number": df["block_number"].to_list(),
        "log_index":    df["log_index"].to_list(),
        "tx_hash":      ["0x" + h.hex() for h in df["transaction_hash"].to_list()],
        "tx_index":     df["transaction_index"].to_list(),
    }
    if "from" in df.columns:
        out["tx_from"] = [addr(b) for b in df["from"].to_list()]
        out["gas_used"] = [None if b is None else int.from_bytes(b, "big") for b in df["gas_used"].to_list()]
        out["gas_price_gwei"] = [None if b is None else int.from_bytes(b, "big") / 1e9 for b in df["effective_gas_price"].to_list()]
    return out


# Сумма в токенах: сырое целое (строкой — без потери точности) и число с учётом знаков после запятой
def amount_cols(prefix, raws, assets, decimals):
    return {
        f"{prefix}_raw": [str(r) for r in raws],
        prefix:          [r / 10 ** decimals[a] if a in decimals else None for r, a in zip(raws, assets)],
    }


# ---------- справочник резервов ----------

# Справочник строится из конфигурации пула и событий Initialized у токенов.
def build_reserves(cfg, init):
    ri  = cfg.filter(pl.col("topic0") == topic("ReserveInitialized(address,address,address,address,address)"))
    rows = []
    for r in ri.iter_rows(named=True):
        d = r["data"]
        rows.append({
            "asset":         addr(r["topic1"]),
            "a_token":       addr(r["topic2"]),
            "stable_debt":   addr(d[0:32]),
            "variable_debt": addr(d[32:64]),
            "rate_strategy": addr(d[64:96]),
            "init_block":    r["block_number"],
        })
    reserves = pl.DataFrame(rows, schema={
        **dict.fromkeys(("asset", "a_token", "stable_debt", "variable_debt", "rate_strategy"), pl.String),
        "init_block": pl.Int64,
    })

    # Децималы и символ берём из события Initialized у aToken: decimals — 3-е слово data, symbol — строка по смещению из 5-го слова
    meta = {}
    for r in init.sort("block_number").iter_rows(named=True):
        d = r["data"]
        dec = word(d, 2)
        off = word(d, 4)
        ln  = word(d, off // 32)
        sym = d[off + 32:off + 32 + ln].decode("utf-8", "replace")
        meta[addr(r["address"])] = (dec, sym)
    reserves = reserves.with_columns(
        pl.col("a_token").replace_strict({k: v[0] for k, v in meta.items()}, default=None, return_dtype=pl.Int64).alias("decimals"),
        pl.col("a_token").replace_strict({k: v[1] for k, v in meta.items()}, default=None, return_dtype=pl.String).alias("a_symbol"),
    )
    # Символ актива: из «aEthUSDC» убираем префикс «aEth»
    reserves = reserves.with_columns(pl.col("a_symbol").str.replace(r"^aEth", "").alias("symbol"))
    return reserves


# ---------- события пула ----------

POOL_EVENTS = {
    "Supply":             "Supply(address,address,address,uint256,uint16)",
    "Withdraw":           "Withdraw(address,address,address,uint256)",
    "Borrow":             "Borrow(address,address,address,uint256,uint8,uint256,uint16)",
    "Repay":              "Repay(address,address,address,uint256,bool)",
    "LiquidationCall":    "LiquidationCall(address,address,address,uint256,uint256,address,bool)",
    "ReserveDataUpdated": "ReserveDataUpdated(address,uint256,uint256,uint256,uint256,uint256)",
    "CollateralEnabled":  "ReserveUsedAsCollateralEnabled(address,address)",
    "CollateralDisabled": "ReserveUsedAsCollateralDisabled(address,address)",
    "UserEModeSet":       "UserEModeSet(address,uint8)",
    "FlashLoan":          "FlashLoan(address,address,address,uint256,uint8,uint256,uint16)",
    "MintedToTreasury":   "MintedToTreasury(address,uint256)",
    "IsolationDebt":      "IsolationModeTotalDebtUpdated(address,uint256)",
    "DeficitCreated":     "DeficitCreated(address,address,uint256)",
    "DeficitCovered":     "DeficitCovered(address,address,uint256)",
    "SwapBorrowRateMode": "SwapBorrowRateMode(address,address,uint8)",
    "RebalanceStable":    "RebalanceStableBorrowRate(address,address)",
    "PositionManagerApproved": "PositionManagerApproved(address,address)",
    "PositionManagerRevoked":  "PositionManagerRevoked(address,address)",
    "Upgraded":                "Upgraded(address)",   # смена реализации прокси пула
}


# Разделяем события пула по назначению и сохраняем порядок внутри транзакций.
def decode_pool(decimals, logs):
    t2n  = {topic(s): n for n, s in POOL_EVENTS.items()}
    logs = logs.with_columns(pl.col("topic0").replace_strict(t2n, default="UNKNOWN", return_dtype=pl.String).alias("event"))
    counts = logs.group_by("event").len().sort("len", descending=True)
    part = lambda n: logs.filter(pl.col("event") == n)

    # Действия пользователей: единая таблица Supply / Withdraw / Borrow / Repay
    frames = []
    for name in ("Supply", "Withdraw", "Borrow", "Repay"):
        df = part(name)
        t1, t2, t3, d = (df[c].to_list() for c in ("topic1", "topic2", "topic3", "data"))
        reserve = [addr(x) for x in t1]
        raws = [word(x, 1 if name in ("Supply", "Borrow") else 0) for x in d]
        cols = base_cols(df) | {"event": [name] * df.height, "reserve": reserve}
        if name == "Supply":
            cols |= {"position": [addr(x) for x in t2], "caller": [addr(x[0:32]) for x in d], "counterparty": [None] * df.height}
        elif name == "Borrow":
            cols |= {"position": [addr(x) for x in t2], "caller": [addr(x[0:32]) for x in d], "counterparty": [None] * df.height}
        elif name == "Withdraw":
            cols |= {"position": [addr(x) for x in t2], "caller": [addr(x) for x in t2], "counterparty": [addr(x) for x in t3]}
        else:
            cols |= {"position": [addr(x) for x in t2], "caller": [addr(x) for x in t3], "counterparty": [None] * df.height}
        cols |= amount_cols("amount", raws, reserve, decimals)
        cols["rate_mode"]   = [word(x, 2) for x in d] if name == "Borrow" else [None] * df.height
        cols["borrow_rate"] = [word(x, 3) / RAY for x in d] if name == "Borrow" else [None] * df.height
        cols["use_atokens"] = [bool(word(x, 1)) for x in d] if name == "Repay" else [None] * df.height
        frames.append(pl.DataFrame(cols, strict=False))
    actions = pl.concat(frames, how="diagonal_relaxed").sort("block_number", "log_index")

    # Ликвидации
    df = part("LiquidationCall")
    d = df["data"].to_list()
    coll = [addr(x) for x in df["topic1"].to_list()]
    debt = [addr(x) for x in df["topic2"].to_list()]
    liq = pl.DataFrame(base_cols(df) | {
        "collateral_asset": coll,
        "debt_asset":       debt,
        "position":         [addr(x) for x in df["topic3"].to_list()],
        "liquidator":       [addr(x[64:96]) for x in d],
        "receive_atoken":   [bool(word(x, 3)) for x in d],
    } | amount_cols("debt_to_cover", [word(x, 0) for x in d], debt, decimals)
      | amount_cols("collateral_seized", [word(x, 1) for x in d], coll, decimals), strict=False)

    # Ставки и индексы начисления процентов
    df = part("ReserveDataUpdated")
    d = df["data"].to_list()
    rdu = pl.DataFrame({
        "time":                 df["time"].to_list(),
        "block_number":         df["block_number"].to_list(),
        "log_index":            df["log_index"].to_list(),
        "reserve":              [addr(x) for x in df["topic1"].to_list()],
        "liquidity_rate":       [word(x, 0) / RAY for x in d],
        "stable_borrow_rate":   [word(x, 1) / RAY for x in d],
        "variable_borrow_rate": [word(x, 2) / RAY for x in d],
        "liquidity_index":      [word(x, 3) / RAY for x in d],
        "variable_borrow_index": [word(x, 4) / RAY for x in d],
        "liquidity_index_raw":  [str(word(x, 3)) for x in d],
        "variable_borrow_index_raw": [str(word(x, 4)) for x in d],
        "liquidity_rate_raw":        [str(word(x, 0)) for x in d],
        "variable_borrow_rate_raw":  [str(word(x, 2)) for x in d],
    })

    # Прочие события пользователя: залог вкл/выкл, eMode, плохой долг, менеджеры позиций, смена типа ставки
    other = []
    for name in ("CollateralEnabled", "CollateralDisabled", "SwapBorrowRateMode", "RebalanceStable"):
        df = part(name)
        other.append(pl.DataFrame(base_cols(df) | {"event": [name] * df.height,
            "reserve": [addr(x) for x in df["topic1"].to_list()], "position": [addr(x) for x in df["topic2"].to_list()]}, strict=False))
    df = part("UserEModeSet")
    other.append(pl.DataFrame(base_cols(df) | {"event": ["UserEModeSet"] * df.height,
        "position": [addr(x) for x in df["topic1"].to_list()], "value": [word(x, 0) for x in df["data"].to_list()]}, strict=False))
    df = part("DeficitCreated")
    debt = [addr(x) for x in df["topic2"].to_list()]
    other.append(pl.DataFrame(base_cols(df) | {"event": ["DeficitCreated"] * df.height,
        "position": [addr(x) for x in df["topic1"].to_list()], "reserve": debt}
        | amount_cols("amount", [word(x, 0) for x in df["data"].to_list()], debt, decimals), strict=False))
    # Покрытие уменьшает дефицит резерва. Вызывающий адрес записан в первом слове data.
    df = part("DeficitCovered")
    debt = [addr(x) for x in df["topic1"].to_list()]
    other.append(pl.DataFrame(base_cols(df) | {"event": ["DeficitCovered"] * df.height, "reserve": debt,
        "counterparty": [addr(x[:32]) for x in df["data"].to_list()]}
        | amount_cols("amount", [word(x, 1) for x in df["data"].to_list()], debt, decimals), strict=False))
    for name in ("PositionManagerApproved", "PositionManagerRevoked"):
        df = part(name)
        other.append(pl.DataFrame(base_cols(df) | {"event": [name] * df.height,
            "position": [addr(x) for x in df["topic1"].to_list()], "counterparty": [addr(x) for x in df["topic2"].to_list()]}, strict=False))
    other = pl.concat(other, how="diagonal_relaxed").sort("block_number", "log_index")

    # Флеш-займы и служебные события протокола
    df = part("FlashLoan")
    d = df["data"].to_list()
    asset = [addr(x) for x in df["topic2"].to_list()]
    flash = pl.DataFrame(base_cols(df) | {
        "target":    [addr(x) for x in df["topic1"].to_list()],
        "initiator": [addr(x[0:32]) for x in d],
        "reserve":   asset,
        "rate_mode": [word(x, 2) for x in d],
    } | amount_cols("amount", [word(x, 1) for x in d], asset, decimals)
      | amount_cols("premium", [word(x, 3) for x in d], asset, decimals), strict=False)

    return counts, actions, liq, rdu, other, flash


# ---------- события токенов (aToken и долговые) ----------

TOKEN_EVENTS = {
    "Transfer":        "Transfer(address,address,uint256)",
    "Mint":            "Mint(address,address,uint256,uint256,uint256)",
    "Burn":            "Burn(address,address,uint256,uint256,uint256)",
    "BalanceTransfer": "BalanceTransfer(address,address,uint256,uint256)",
}


# Сопоставляем события с резервами и сохраняем сырые значения для расчёта балансов.
def decode_tokens(reserves, logs):
    t2n  = {topic(s): n for n, s in TOKEN_EVENTS.items()}
    logs = logs.with_columns(pl.col("topic0").replace_strict(t2n, default="OTHER", return_dtype=pl.String).alias("event"))
    counts = logs.group_by("event").len().sort("len", descending=True)
    logs = logs.filter(pl.col("event") != "OTHER")

    # Какой это токен: aToken, переменный или стабильный долг, и чей резерв
    kind, res, dec = {}, {}, {}
    for r in reserves.iter_rows(named=True):
        for k, col in (("a", "a_token"), ("variable_debt", "variable_debt"), ("stable_debt", "stable_debt")):
            if r[col] in (None, "0x" + "0" * 40):
                continue
            kind[r[col]] = k
            res[r[col]] = r["asset"]
            dec[r[col]] = r["decimals"]
    logs = logs.with_columns(("0x" + pl.col("address").bin.encode("hex")).alias("token"))
    d, t1, t2, tok, ev = (logs[c].to_list() for c in ("data", "topic1", "topic2", "token", "event"))
    raws = [word(x, 0) for x in d]
    out = pl.DataFrame(base_cols(logs) | {
        "event":            ev,
        "token":            tok,
        "token_kind":       [kind.get(t) for t in tok],
        "reserve":          [res.get(t) for t in tok],
        "from_or_caller":   [addr(x) for x in t1],
        "to_or_target":     [addr(x) for x in t2],
        "value_raw":        [str(r) for r in raws],
        "value":            [r / 10 ** dec[t] if dec.get(t) is not None else None for r, t in zip(raws, tok)],
        "balance_increase": [word(x, 1) if e in ("Mint", "Burn") else None for x, e in zip(d, ev)],
        "balance_increase_raw": [str(word(x, 1)) if e in ("Mint", "Burn") else None for x, e in zip(d, ev)],
        "index_raw":        [str(word(x, 2)) if e in ("Mint", "Burn") else (str(word(x, 1)) if e == "BalanceTransfer" else None) for x, e in zip(d, ev)],
        "index":            [word(x, 2) / RAY if e in ("Mint", "Burn") else (word(x, 1) / RAY if e == "BalanceTransfer" else None) for x, e in zip(d, ev)],
    }, strict=False)
    return counts, out


# ---------- конфигуратор и оракул ----------

CONFIG_EVENTS = [
    "CollateralConfigurationChanged(address,uint256,uint256,uint256)", "ReserveFrozen(address,bool)",
    "ReservePaused(address,bool)", "ReserveBorrowing(address,bool)", "ReserveActive(address,bool)",
    "ReserveFlashLoaning(address,bool)", "SupplyCapChanged(address,uint256,uint256)", "BorrowCapChanged(address,uint256,uint256)",
    "ReserveFactorChanged(address,uint256,uint256)", "LiquidationProtocolFeeChanged(address,uint256,uint256)",
    "DebtCeilingChanged(address,uint256,uint256)", "BorrowableInIsolationChanged(address,bool)",
    "SiloedBorrowingChanged(address,bool,bool)", "EModeAssetCategoryChanged(address,uint8,uint8)",
    "AssetCollateralInEModeChanged(address,uint8,bool)", "AssetBorrowableInEModeChanged(address,uint8,bool)",
    "ReserveInterestRateStrategyChanged(address,address,address)", "ReserveInterestRateDataChanged(address,address,bytes)",
    "LiquidationGracePeriodChanged(address,uint40)", "PendingLtvChanged(address,uint256)", "ReserveDropped(address)",
    "ReserveInitialized(address,address,address,address,address)", "UnbackedMintCapChanged(address,uint256,uint256)",
    "ATokenUpgraded(address,address,address)", "VariableDebtTokenUpgraded(address,address,address)",
    "StableDebtTokenUpgraded(address,address,address)", "ReserveStableRateBorrowing(address,bool)",
    "AssetSourceUpdated(address,address)", "FallbackOracleUpdated(address)", "BaseCurrencySet(address,uint256)",
    "PoolUpdated(address,address)", "PoolConfiguratorUpdated(address,address)", "PriceOracleUpdated(address,address)",
    "ACLManagerUpdated(address,address)", "PriceOracleSentinelUpdated(address,address)", "PoolDataProviderUpdated(address,address)",
    "AssetLtvzeroInEModeChanged(address,uint8,bool)", "OwnershipTransferred(address,address)", "Upgraded(address)",
    "AddressSet(bytes32,address,address)", "AddressSetAsProxy(bytes32,address,address,address)", "MarketIdSet(string,string)",
    "FlashloanPremiumTotalUpdated(uint128,uint128)", "FlashloanPremiumToProtocolUpdated(uint128,uint128)",
    "ACLAdminUpdated(address,address)",
]
# EMode-категории: первое поле — номер категории, адреса актива нет
EMODE_EVENTS = ["EModeCategoryAdded(uint8,uint256,uint256,uint256,address,string)", "EModeCategoryDataSet(uint8,uint16,uint16,uint16,string)"]


# Декодируем журнал исторических настроек и обновлений оракула.
def decode_config(logs):
    t2n  = {topic(s): s.split("(")[0] for s in CONFIG_EVENTS + EMODE_EVENTS}
    logs = logs.with_columns(pl.col("topic0").replace_strict(t2n, default="UNKNOWN", return_dtype=pl.String).alias("event"))
    d = logs["data"].to_list()
    out = pl.DataFrame(base_cols(logs) | {
        "contract": ["0x" + a.hex() for a in logs["address"].to_list()],
        "event":    logs["event"].to_list(),
        "topic0":   ["0x" + t.hex() for t in logs["topic0"].to_list()],
        "subject":  [addr(x) if x is not None else None for x in logs["topic1"].to_list()],   # обычно адрес актива
        "topic2":   [addr(x) if x is not None else None for x in logs["topic2"].to_list()],
        # Первые три слова data без интерпретации: для каждого события смысл свой (см. заметку)
        "w0": [str(word(x, 0)) if x is not None and len(x) >= 32 else None for x in d],
        "w1": [str(word(x, 1)) if x is not None and len(x) >= 64 else None for x in d],
        "w2": [str(word(x, 2)) if x is not None and len(x) >= 96 else None for x in d],
    }, strict=False)
    return out


