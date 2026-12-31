"""ETL Aave v3 Core: выгрузка, исторические состояния и сверка с контрактами."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
from dotenv import load_dotenv

from ..paths import DATA, ENV_FILE, ROOT
from ..protocol import (EXCLUDED_ADDRESSES_PATH, TEST_FROM_BLOCK, VALIDATION_FROM_BLOCK,
                        load_excluded_addresses, protocol_manifest)
from .archive import market_at, prices_at, verify
from .decode import POOL_TABLES, build_reserves, decode_config, decode_pool, decode_tokens
from .sources import CoverageGap, ETL_VERSION, PART_SIZE, START, TOKEN_INIT, TX_CONTEXT, block_scan, fetch, logs_at, sources
from .state import KEY, account_states, balance_changes, exposures, ledger, positions_at, user_modes, value_positions, with_oracle_price
from .sync import DEFAULT_CHUNK, FINALITY_BLOCKS, MIN_NEW_BLOCKS, sync_latest

ORACLE_PRICES = DATA / "interim" / "oracle" / "oracle_prices.parquet"

# Известные официальные адаптеры Aave v3, вызывающие пул от имени позиции пользователя.
KNOWN_ADAPTERS = {
    "0xd01607c3c5ecaba394d8be377a08590149325722": "weth_gateway",          # WrappedTokenGatewayV3
    "0xd7852e139a7097e119623de0751ae53a61efb442": "debt_switch",           # Aave: Debt Switch V3
    "0xadc0a53095a0af87f3aa29fe0715b5c28016364e": "swap_collateral",       # Aave: Swap Collateral Adapter
    "0x35bb522b102326ea3f1141661df4626c87000e3e": "repay_with_collateral", # Aave: Repay With Collateral V3
}


# При пустом списке значений декодер ABI не может вывести тип столбца.
def type_empty_columns(frame):
    types = {
        "time": pl.Datetime,
        **dict.fromkeys(("block_number", "log_index", "tx_index", "gas_used", "value", "rate_mode"), pl.Int64),
        **dict.fromkeys(("receive_atoken", "use_atokens"), pl.Boolean),
        **dict.fromkeys(("amount", "gas_price_gwei", "borrow_rate", "debt_to_cover", "collateral_seized",
                         "liquidity_rate", "stable_borrow_rate", "variable_borrow_rate", "liquidity_index",
                         "variable_borrow_index", "premium"), pl.Float64),
    }
    return frame.cast({col: types.get(col, pl.String) for col, dtype in frame.schema.items() if dtype == pl.Null})


# Справочник активов строим по событиям листинга и инициализации токенов.
def read_reserves(parts):
    config = pl.concat([logs_at(src["config"], lo, hi) for lo, hi, src in parts])
    init   = pl.concat([logs_at(src["tokens"], lo, hi, signature=TOKEN_INIT) for lo, hi, src in parts])
    return build_reserves(config, init)


# Читаем и проверяем каждый диапазон перед записью нормализованных таблиц.
def decode(parts, reserves, work):
    decimals = dict(zip(reserves["asset"], reserves["decimals"], strict=True))
    balances = {}
    gho_indices = {}
    for lower, upper, src in parts:
        for start in range(lower, upper, PART_SIZE):
            end    = min(start + PART_SIZE, upper)
            blocks = block_scan(start, end, src).collect()
            if blocks.height != end - start or blocks["block_number"].n_unique() != blocks.height:
                raise ValueError(f"Неполные или повторяющиеся блоки в [{start}, {end})")
            tables = {}
            for stream in ("pool", "tokens", "config"):
                logs = logs_at(src[stream], start, end, blocks)
                if logs.height != logs.select("block_number", "log_index").n_unique():
                    raise ValueError(f"Дубликаты в потоке {stream} в [{start}, {end})")
                if stream == "pool":
                    if "from" not in logs.columns:
                        logs = logs.with_columns(pl.lit(None, dtype=pl.Binary).alias(col) for col in TX_CONTEXT)
                    # Левое соединение сохраняет лог, даже если его транзакция не найдена.
                    if any(logs.select(TX_CONTEXT).null_count().row(0)):
                        raise ValueError(f"Неполный контекст транзакций пула в [{start}, {end})")
                    _, *decoded = decode_pool(decimals, logs)
                    tables.update(zip(POOL_TABLES, decoded, strict=True))
                if stream == "tokens":
                    _, tokens = decode_tokens(reserves, logs)
                    if tokens["token_kind"].null_count():
                        raise ValueError("Найдено событие токена вне справочника резервов")
                    tables["balance_deltas"] = ledger(tokens, balances, gho_indices)
                if stream == "config":
                    tables["config_events"] = decode_config(logs)
            folder = work / str(start)
            folder.mkdir()
            tables["blocks"] = blocks
            for name, table in tables.items():
                type_empty_columns(table).write_parquet(folder / f"{name}.parquet")
            print(f"Декодированы блоки [{start}, {end})", flush=True)


# Партиции различаются по наличию событий, а пустые столбцы — по типу Null.
def table_at(work, name):
    files = sorted(work.glob(f"*/{name}.parquet"))
    return pl.concat([pl.scan_parquet(file) for file in files], how="diagonal_relaxed")


# Переатрибутируем Withdraw официальных адаптеров (WETHGateway, RepayWithCollateral, SwapCollateral)
# на реального владельца позиции: адаптер переводит aToken на себя перед вызовом Pool.withdraw.
def attribute_adapter_withdraws(actions):
    adapters = list(KNOWN_ADAPTERS)
    # В составных транзакциях (RepayWithCollateral, SwapCollateral) реальная позиция указана в парном событии.
    paired = (
        actions.filter(pl.col("caller").is_in(adapters) & ~pl.col("position").is_in(adapters))
        .group_by("tx_hash", "caller")
        .agg(
            pl.col("position").first().alias("_paired_pos"),
            pl.col("position").n_unique().alias("_paired_n"),
        )
        .filter(pl.col("_paired_n") == 1)
        .select("tx_hash", "caller", "_paired_pos")
    )
    is_adapter_wd = (pl.col("event") == "Withdraw") & pl.col("position").is_in(adapters)
    return (
        actions.join(paired, on=["tx_hash", "caller"], how="left")
        .with_columns(
            pl.when(is_adapter_wd)
            .then(pl.coalesce("_paired_pos", "tx_from", "position"))
            .otherwise(pl.col("position"))
            .alias("position")
        )
        .drop("_paired_pos")
    )


# Каждая строка роли ссылается на тот же log_index, исходные события и объёмы хранятся отдельно.
def roles(actions, liq, flash, flags):
    # Приводим разные поля адреса к общему ключу участника и сохраняем контекст вызова.
    def participant(frame, address, role, *, voluntary=True, has_caller=False):
        user_expr    = pl.col(address).cast(pl.String)
        caller_expr  = pl.col("caller").cast(pl.String) if has_caller else pl.lit(None, dtype=pl.String)
        tx_from      = pl.col("tx_from").cast(pl.String)
        via_adapter  = caller_expr.is_not_null() & (caller_expr != user_expr)
        via_contract = tx_from.is_not_null() & (tx_from != user_expr)
        adapter_kind = (
            pl.when(via_adapter)
            .then(caller_expr.replace_strict(KNOWN_ADAPTERS, default="other_adapter", return_dtype=pl.String))
            .otherwise(pl.lit(None, dtype=pl.String))
        )
        return frame.select(
            "block_number", "log_index", "tx_index", "tx_hash", "time", "event",
            user_expr.alias("user"),
            (pl.col("event").replace_strict(role, return_dtype=pl.String) if isinstance(role, dict)
             else pl.lit(role)).alias("role"),
            pl.lit(voluntary).alias("voluntary"),
            caller_expr.alias("caller"),
            tx_from.alias("tx_from"),
            via_adapter.alias("via_adapter"),
            via_contract.alias("via_contract"),
            adapter_kind.alias("adapter_kind"),
        )

    adapters   = list(KNOWN_ADAPTERS)
    actions    = attribute_adapter_withdraws(actions)
    liq        = liq.with_columns(pl.lit("LiquidationCall").alias("event"))
    flash      = flash.with_columns(pl.lit("FlashLoan").alias("event"))
    flag_roles = {
        "UserEModeSet":       "emode_user",
        "CollateralEnabled":  "collateral_enabler",
        "CollateralDisabled": "collateral_disabler",
    }
    # Технические CollateralEnabled/Disabled самих адаптеров при транзите aToken не являются решениями.
    pos_flags  = flags.filter(pl.col("event").is_in(list(flag_roles)) & ~pl.col("position").is_in(adapters))
    return pl.concat([
        # Согласованная единица наблюдения — позиция (onBehalfOf), включая вызовы через адаптеры.
        participant(actions, "position", {"Supply": "supplier", "Withdraw": "withdrawer",
                                          "Borrow": "borrower", "Repay": "repayer"}, has_caller=True),
        participant(pos_flags, "position", flag_roles),
        participant(liq, "liquidator", "liquidator"),
        participant(liq, "position", "liquidated", voluntary=False),
        participant(flash, "initiator", "flash_initiator"),
        participant(flash.filter(pl.col("target") != pl.col("initiator")), "target", "flash_receiver", voluntary=False),
    ], how="vertical_relaxed").filter(pl.col("user").is_not_null())


# Суммируем дефицит в целых единицах каждого актива, включая историю перед окном.
def deficit_changes(flags):
    return (flags.filter(pl.col("event").is_in(["DeficitCreated", "DeficitCovered"]))
            .sort("block_number", "log_index").with_columns(
                (pl.col("amount_raw").cast(pl.Int128) *
                 pl.when(pl.col("event") == "DeficitCreated").then(1).otherwise(-1)).alias("delta_raw"))
            .with_columns(pl.col("delta_raw").cum_sum().over("reserve").alias("outstanding_deficit_raw")))


# Наблюдаемые потоки для исторической проверки симуляции.
def observed_flows(actions, liquidations, deficits, prices, reserves, window, args):
    columns = ("block_number", "time", "event", "reserve", "amount", "amount_raw")
    sides   = [actions.filter(window).select(columns)]
    liquidations = liquidations.filter(window)
    # Обе стороны ликвидации приводим к той же схеме, что и обычные действия.
    for event, asset, amount in (("LiquidationDebt", "debt_asset", "debt_to_cover"),
                                 ("LiquidationCollateral", "collateral_asset", "collateral_seized")):
        sides.append(liquidations.select("block_number", "time", pl.lit(event).alias("event"),
                                         pl.col(asset).alias("reserve"), pl.col(amount).alias("amount"),
                                         pl.col(f"{amount}_raw").alias("amount_raw")))
    sides.append(deficits.lazy().filter(window).select(columns))
    flows = with_oracle_price(pl.concat(sides, how="vertical_relaxed"), prices.lazy())
    daily = flows.with_columns(
        pl.col("time").dt.date().alias("day_utc"),
        period(pl.col("block_number"), args).alias("split"),
        (pl.col("amount") * pl.col("price_usd")).alias("usd"),
        (pl.col("block_number") - pl.col("price_block")).alias("price_lag_blocks"),
    )
    keys   = ["day_utc", "split", "reserve", "event"]
    totals = daily.group_by(keys).agg(
        pl.len().alias("events"), pl.col("amount_raw").cast(pl.Int128).sum().alias("volume_raw"),
        pl.col("usd").sum().alias("volume_usd"), pl.col("usd").null_count().alias("unpriced_events"),
        pl.col("price_lag_blocks").max().alias("max_price_lag_blocks"),
    )
    # При пропущенной цене частичная сумма не описывает оборот за день.
    totals  = totals.with_columns(pl.when(pl.col("unpriced_events") == 0).then("volume_usd").alias("volume_usd"))
    symbols = reserves.lazy().select(pl.col("asset").alias("reserve"), "symbol")
    return totals.join(symbols, on="reserve", how="left").sort(keys).collect()


# Границы периода вводятся явно, одним набором для решений и интервалов.
def period(block, args):
    if args.validation_from is None:
        return pl.lit("unassigned")
    return (pl.when(block < args.validation_from).then(pl.lit("train"))
            .when(block < args.test_from).then(pl.lit("validation")).otherwise(pl.lit("test")))


# К каждому решению присоединяем состояние, возраст адреса и флаг эксплойтера до начала блока.
def decision_events(tables, blocks, window, args, excluded=frozenset()):
    participants = roles(tables["actions"], tables["liquidations"], tables["flash_loans"], tables["user_flags"])
    clock        = blocks.lazy().select("block_number", "time")

    # Первым появлением может быть как действие, так и входящий перевод.
    keys        = ["user", "block_number"]
    appearances = pl.concat([participants.select(keys), tables["balance_deltas"].select(keys)], how="vertical_relaxed")
    first_seen  = appearances.group_by("user").agg(pl.col("block_number").min())
    first_seen  = first_seen.join(clock, on="block_number").rename({"block_number": "first_seen_block", "time": "first_seen_time"})

    # Решение в блоке B получает состояние на конец B−1.
    excluded_list = sorted(excluded)
    events = participants.filter(window).with_columns(
        (pl.col("block_number") - 1).alias("state_block"),
        period(pl.col("block_number"), args).alias("split"),
        pl.col("user").is_in(excluded_list).alias("is_excluded_exploit"),
    )
    state_clock = clock.rename({"block_number": "state_block", "time": "state_time"})
    events      = events.join(first_seen, on="user").join(state_clock, on="state_block", how="left")

    # При первом появлении адрес ещё не наблюдался в предыдущем блоке.
    already_seen = pl.col("first_seen_block") <= pl.col("state_block")
    age          = (pl.col("state_time") - pl.col("first_seen_time")).dt.total_seconds()
    return events.with_columns(pl.when(already_seen).then(age).alias("age_seconds")).drop("first_seen_block", "first_seen_time")


# Эпизод открывается в блоке после появления баланса. Длительность считается по временам начала блоков.
def clip_exposures(intervals, blocks, args):
    boundaries = [args.start, args.end] if args.validation_from is None else [
        args.start, args.validation_from, args.test_from, args.end,
    ]
    clock  = blocks.filter(pl.col("block_number").is_between(args.start, args.end))
    frames = []
    for lo, hi in zip(boundaries, boundaries[1:]):
        part = intervals.filter(
            ((pl.col("start_state_block") + 1) < hi) &
            (pl.col("end_state_block").is_null() | ((pl.col("end_state_block") + 1) > lo)))
        frames.append(part.select(
            "user", "start_state_block",
            pl.max_horizontal(pl.col("start_state_block") + 1, pl.lit(lo)).alias("start_block"),
            pl.min_horizontal(pl.col("end_state_block").fill_null(hi - 1) + 1, pl.lit(hi)).alias("end_block"),
            period(pl.lit(lo), args).alias("split"),
        ))
    combined = pl.concat(frames)
    for name in ("start", "end"):
        key = f"{name}_block"
        combined = combined.join(clock.select(pl.col("block_number").alias(key), pl.col("time").alias(f"{name}_time")),
                                 on=key, how="left", validate="m:1")
    return combined.with_columns((pl.col("end_time") - pl.col("start_time")).dt.total_seconds().alias("exposure_seconds"))


# Цены из RPC имеют приоритет в тех же блоках. As-of дальше никогда не смотрит вперёд.
def load_prices(files, end):
    if not files:
        return pl.DataFrame(schema={"asset": pl.String, "block_number": pl.Int64, "price_usd": pl.Float64})
    columns = ["asset", "block_number", "price_usd"]
    prices  = pl.concat([pl.scan_parquet(path).select(columns) for path in files])
    return prices.filter(pl.col("block_number") < end).unique(["asset", "block_number"], keep="last").collect()


# Локальные пути остаются переносимыми вместе с репозиторием.
def manifest_path(path):
    path = path.resolve()
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


# Публикуем таблицы окна и журналы, для которых нужна вся предыстория.
def write_event_tables(tables, window, output):
    # Газ сохраняем ровно один раз на транзакцию и держим отдельно от входов модели.
    tx_cols = ["block_number", "tx_index", "tx_hash", "tx_from", "gas_used", "gas_price_gwei"]
    tx_all  = [tables[k].filter(window).select(tx_cols)
               for k in ("actions", "liquidations", "flash_loans", "user_flags")]
    (pl.concat(tx_all, how="vertical_relaxed").unique("tx_hash")
     .sort("block_number", "tx_index").sink_parquet(output / "transactions.parquet"))
    for name, frame in tables.items():
        if name not in ("balance_deltas", "user_flags", "reserve_rates", "config_events"):
            frame = frame.filter(window)
        frame.drop("gas_used", "gas_price_gwei", strict=False).sink_parquet(output / f"{name}.parquet")


# Собираем состояние, разметку и инициализацию симуляции во временной папке.
def build(args):
    parts    = list(sources(START, args.end))
    reserves = read_reserves(parts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".etl-") as tmp:
        root    = Path(tmp)
        staging = root / "staging"
        output  = root / "output"
        staging.mkdir()
        output.mkdir()
        decode(parts, reserves, staging)
        tables = {name: table_at(staging, name) for name in (*POOL_TABLES, "config_events", "balance_deltas")}
        blocks = table_at(staging, "blocks").collect()
        window = pl.col("block_number").is_between(args.start, args.end, closed="left")
        try:
            _, _, boundary_sources = next(sources(args.end, args.end + 1))
        except CoverageGap:
            boundary_sources = parts[-1][2]
        boundary = block_scan(args.end, args.end + 1, boundary_sources).collect()
        if boundary.height != 1:
            raise ValueError("Отсутствует заголовок исключающего блока. Длительность последнего окна неизвестна.")
        blocks = pl.concat([blocks, boundary])
        blocks.filter(window).write_parquet(output / "blocks.parquet")

        write_event_tables(tables, window, output)
        excluded_path = getattr(args, "excluded_addresses", None)
        if excluded_path is None and EXCLUDED_ADDRESSES_PATH.is_file():
            excluded_path = EXCLUDED_ADDRESSES_PATH
        excluded  = load_excluded_addresses(excluded_path) if excluded_path is not None else frozenset()
        decisions = decision_events(tables, blocks, window, args, excluded=excluded)
        decisions.sink_parquet(output / "decision_events.parquet")

        changes = balance_changes(tables["balance_deltas"].collect())
        changes.write_parquet(output / "balance_changes.parquet")
        clip_exposures(exposures(changes), blocks, args).write_parquet(output / "exposures.parquet")
        reserves.write_parquet(output / "reserves.parquet")
        flags  = tables["user_flags"].collect()
        rates  = tables["reserve_rates"].collect()
        config = tables["config_events"].collect()
        price_files = ([ORACLE_PRICES] if ORACLE_PRICES.is_file() else []) + args.prices
        prices      = load_prices(price_files, args.end)
        prices.write_parquet(output / "oracle_prices.parquet")
        deficits = deficit_changes(flags).drop("gas_used", "gas_price_gwei", strict=False)
        deficits.write_parquet(output / "deficits.parquet")
        observed_flows(tables["actions"], tables["liquidations"], deficits, prices, reserves, window, args).write_parquet(
            output / "observed_flows_daily.parquet")

        # Инициализацию строим на предыдущем блоке начала окна и каждого заданного периода.
        starts      = [b for b in (args.start, args.validation_from, args.test_from) if b is not None]
        checkpoints = sorted({b - 1 for b in starts} | set(args.checkpoint))
        for block in checkpoints:
            active = (changes.filter(pl.col("block_number") <= block).group_by("user", "token")
                      .agg(pl.col("scaled").sort_by("block_number").last()).filter(pl.col("scaled") > 0))
            query = active.select("user").unique().with_columns(pl.lit(block, dtype=pl.Int64).alias("state_block"))
            query = user_modes(query, flags)
            detail = value_positions(positions_at(query, changes), blocks, reserves, rates, flags, config, prices)
            detail.write_parquet(output / f"checkpoint_{block}_positions.parquet")
            account_states(query, detail).write_parquet(output / f"checkpoint_{block}_accounts.parquet")

        # Считаем признаки для адреса в предыдущем блоке один раз, даже если там несколько транзакций.
        keys  = pl.scan_parquet(output / "decision_events.parquet").select("user", "state_block").unique()
        query = user_modes(keys.collect(), flags)
        state = output / "decision_states"
        state.mkdir()
        # Даже у пустого окна есть один читаемый файл состояний с обычной схемой.
        parts_to_value = query.sort("state_block").iter_slices(100_000) if query.height else [query]
        for i, part in enumerate(parts_to_value):
            detail = value_positions(positions_at(part, changes), blocks, reserves, rates, flags, config, prices)
            account_states(part, detail).write_parquet(state / f"{i:04d}.parquet")

        previous = blocks.filter(pl.col("block_number") == args.start - 1)["time"]
        manifest = {
            "etl_version": ETL_VERSION, "chain_id": 1, "history_start": START, "start": args.start, "end_exclusive": args.end,
            "before_start_time": previous.item().isoformat() if len(previous) else None,
            "end_time": boundary["time"].item().isoformat(),
            "state_for_event": "end of block B-1", "checkpoint_blocks": checkpoints,
            "validation_from": args.validation_from, "test_from": args.test_from,
            "protocol": protocol_manifest(excluded_path),
            "sources": [{"start": lo, "end": hi, "pool": manifest_path(src["pool"])} for lo, hi, src in parts],
            "price_files": [manifest_path(path) for path in price_files],
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
        output.rename(args.out)
        print(f"Результат: {args.out}")


# Перед сверкой убираем лаг цены в выбранном блоке архивным срезом.
def verify_checkpoint(args):
    base = args.dataset
    rows = pl.read_parquet(base / f"checkpoint_{args.block}_accounts.parquet")
    detail = pl.read_parquet(base / f"checkpoint_{args.block}_positions.parquet")
    if args.users:
        # Адрес без открытой позиции тоже можно проверить, включая исторически закрытые пары.
        users = sorted({u.lower() for u in args.users})
        rows = pl.DataFrame({"user": users, "state_block": [args.block] * len(users)})
    else:
        # Включаем заёмщиков, вкладчиков, eMode и GHO в детерминированную выборку.
        groups = [rows.filter(pl.col("debt_usd") > 0), rows.filter(pl.col("debt_usd") == 0)]
        for predicate in (pl.col("emode") > 0, pl.col("symbol") == "GHO"):
            groups.append(rows.join(detail.filter(predicate).select("user").unique(), on="user", how="semi"))
        rows = pl.concat([group.sort("user").head(args.sample) for group in groups]).unique()
    detail = detail.join(rows.select("user"), on="user", how="semi")
    if rows.is_empty():
        raise ValueError("В срезе нет подходящих адресов")
    # В старых срезах отсутствуют целые стоимости. Переоцениваем исходные scaled-балансы тем же путём, что и build.
    flags    = pl.read_parquet(base / "user_flags.parquet")
    query    = user_modes(rows.select("user", "state_block"), flags)
    blocks   = detail.select(pl.col("state_block").alias("block_number"), pl.col("state_time").alias("time")).unique()
    holdings = detail.select(*KEY, "state_block", "scaled").join(query, on=["user", "state_block"])
    detail   = value_positions(holdings, blocks, pl.read_parquet(base / "reserves.parquet"),
                               pl.read_parquet(base / "reserve_rates.parquet"), flags,
                               pl.read_parquet(base / "config_events.parquet"), prices_at([args.block]))
    accounts = account_states(query, detail)
    known = (pl.scan_parquet(base / "balance_changes.parquet")
             .filter((pl.col("block_number") <= args.block) & pl.col("user").is_in(rows["user"].to_list()))
             .group_by("user", "token", "reserve", "token_kind")
             .agg(pl.col("scaled").sort_by("block_number").last()).collect())
    absent = (known.join(detail.select("user", "token"), on=["user", "token"], how="anti")
              .with_columns(pl.lit(args.block, dtype=pl.Int64).alias("state_block")))
    accounts, balances = verify(accounts, pl.concat([detail, absent], how="diagonal_relaxed"))
    args.out.mkdir(parents=True, exist_ok=False)
    accounts.write_parquet(args.out / "accounts.parquet")
    balances.write_parquet(args.out / "balances.parquet")
    print(accounts.select(pl.len().alias("users"), pl.col("hf_error").abs().max().alias("max_hf_error")))
    print(balances.select(pl.len().alias("balances"), (pl.col("scaled_error") == 0).sum().alias("exact")))


# Точка входа для воспроизводимой обработки и независимых архивных запросов.
def main():
    load_dotenv(ENV_FILE)
    parser = argparse.ArgumentParser(description=__doc__)
    sub    = parser.add_subparsers(dest="command", required=True)
    get    = sub.add_parser("fetch")
    sync   = sub.add_parser("sync")
    make   = sub.add_parser("build")
    prices = sub.add_parser("prices")
    check  = sub.add_parser("verify")
    market = sub.add_parser("market")
    for command in (get, make, prices):
        command.add_argument("--start", type=int, required=True)
        command.add_argument("--end", type=int, required=True, help="Исключающий номер блока")
    for command in (make, prices, check, market):
        command.add_argument("--out", type=Path, required=True)
    make.add_argument("--validation-from", type=int)
    make.add_argument("--test-from", type=int)
    make.add_argument("--use-protocol", action="store_true",
                      help="Взять границы validation/test из aave_sim.protocol")
    make.add_argument("--excluded-addresses", type=Path,
                      help="JSON со списком исключённых адресов эксплойтеров")
    make.add_argument("--checkpoint", type=int, action="append", default=[])
    make.add_argument("--prices", type=Path, action="append", default=[])
    sync.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK,
                      help=f"Размер одного чанка в блоках (по умолчанию {DEFAULT_CHUNK}, максимум {PART_SIZE})")
    sync.add_argument("--finality-blocks", type=int, default=FINALITY_BLOCKS,
                      help=f"Отступ от текущей высоты сети в блоках (по умолчанию {FINALITY_BLOCKS})")
    sync.add_argument("--min-blocks", type=int, default=MIN_NEW_BLOCKS,
                      help=f"Минимальное число новых блоков для выгрузки (по умолчанию {MIN_NEW_BLOCKS})")
    sync.add_argument("--max-chunks", type=int, help="Максимум чанков за один запуск")
    sync.add_argument("--log-file", type=Path, help="Путь к ротируемому лог-файлу")
    prices.add_argument("--step", type=int, required=True)
    for command in (check, market):
        command.add_argument("--dataset", type=Path, required=True)
        command.add_argument("--block", type=int, required=True)
    check.add_argument("--sample", type=int, default=5)
    check.add_argument("--users", nargs="+")
    args = parser.parse_args()
    if args.command in ("fetch", "build", "prices") and not START <= args.start < args.end:
        parser.error(f"Нужен диапазон {START} <= start < end")
    if args.command not in ("fetch", "sync") and args.out.exists():
        parser.error("Путь результата уже существует. Укажи новый путь.")
    if args.command == "fetch":
        if args.end - args.start > PART_SIZE:
            parser.error(f"Одна выгрузка ограничена {PART_SIZE} блоками")
        print(asyncio.run(fetch(args.start, args.end)))
    if args.command == "sync":
        if not 1 <= args.chunk_size <= PART_SIZE:
            parser.error(f"Размер чанка должен быть в [1, {PART_SIZE}]")
        if args.finality_blocks < 1:
            parser.error("Отступ финализации должен быть >= 1")
        if args.min_blocks < 1:
            parser.error("Порог min-blocks должен быть >= 1")
        if args.max_chunks is not None and args.max_chunks < 1:
            parser.error("max-chunks должен быть >= 1")
        asyncio.run(sync_latest(
            chunk_size=args.chunk_size,
            finality_blocks=args.finality_blocks,
            min_blocks=args.min_blocks,
            max_chunks=args.max_chunks,
            log_file=args.log_file,
        ))
    if args.command == "build":
        if args.use_protocol:
            if args.validation_from is not None or args.test_from is not None:
                parser.error("Не совмещай --use-protocol с явными --validation-from / --test-from")
            args.validation_from = VALIDATION_FROM_BLOCK
            args.test_from       = TEST_FROM_BLOCK
        if (args.validation_from is not None or args.test_from is not None) and not (
            args.validation_from is not None and args.test_from is not None
            and args.start < args.validation_from < args.test_from < args.end
        ):
            parser.error("Нужны start < validation-from < test-from < end")
        if args.excluded_addresses is not None and not args.excluded_addresses.is_file():
            parser.error("Указан отсутствующий файл списка исключений")
        if any(not START <= b < args.end for b in args.checkpoint):
            parser.error("Checkpoint вне сохранённой истории")
        if any(not path.is_file() for path in args.prices):
            parser.error("Указан отсутствующий Parquet цен")
        build(args)
    if args.command == "prices":
        if args.step < 1:
            parser.error("Шаг цен должен быть положительным")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        prices_at(list(range(args.start, args.end, args.step))).write_parquet(args.out)
    if args.command == "verify":
        if args.sample < 1:
            parser.error("Размер выборки должен быть положительным")
        verify_checkpoint(args)
    if args.command == "market":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        market_at(args.block, pl.read_parquet(args.dataset / "reserves.parquet")).write_parquet(args.out)
