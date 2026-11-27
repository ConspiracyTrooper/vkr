"""Проверка и получение исторических состояний через архивный Ethereum JSON-RPC."""

import json
import os
import ssl
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import certifi
import polars as pl
from hypersync import signature_to_topic0

from .sources import AAVE_V3_POOL, PROVIDER

SSL_CTX = ssl.create_default_context(cafile=certifi.where())


# Селектор ABI занимает первые четыре байта хеша сигнатуры.
def selector(signature):
    return signature_to_topic0(signature)[:10]


# Блок запроса задаётся явно. Ошибки архивного узла никогда не превращаются в нули.
def rpc_batch(calls, *, optional_view=False):
    url = os.environ.get("ETH_ARCHIVE_RPC_URL")
    if not url:
        raise ValueError("Задай ETH_ARCHIVE_RPC_URL для архивных вызовов")
    size = int(os.environ.get("ETH_ARCHIVE_BATCH_SIZE", "3"))
    if size < 1:
        raise ValueError("ETH_ARCHIVE_BATCH_SIZE должен быть положительным")
    results = []
    for offset in range(0, len(calls), size):
        chunk = calls[offset:offset + size]
        reqs  = [{"jsonrpc": "2.0", "id": i, "method": method, "params": params}
                 for i, (method, params) in enumerate(chunk)]
        req = Request(url, json.dumps(reqs).encode(), {"content-type": "application/json"})
        for attempt in range(3):
            try:
                with urlopen(req, timeout=30, context=SSL_CTX) as response:
                    data = json.load(response)
                break
            except (URLError, TimeoutError):
                if attempt == 2:
                    raise RuntimeError("Архивный RPC недоступен после трёх попыток") from None
                time.sleep(2 ** attempt)
        if (not isinstance(data, list) or len(data) != len(chunk)
                or {item.get("id") for item in data} != set(range(len(chunk)))):
            raise RuntimeError("Архивный RPC вернул неполный пакет")
        for item in sorted(data, key=lambda entry: entry["id"]):
            result = item.get("result")
            if result is None or result == "0x":
                if optional_view and (result == "0x" or "execution reverted" in
                                      item.get("error", {}).get("message", "").lower()):
                    results.append(None)
                    continue
                # Не выводим ответ с ошибкой, где провайдер может вернуть URL с ключом.
                raise RuntimeError(f"Архивный RPC не выполнил {chunk[item['id']][0]}; проверь номер блока и поддержку архива")
            results.append(result)
    return results


# Все аргументы проверяются до ABI-кодирования.
def address_word(value):
    if not isinstance(value, str) or len(value) != 42 or not value.startswith("0x"):
        raise ValueError(f"Неверный адрес Ethereum: {value!r}")
    return format(int(value, 16), "064x")


# Для вызовов используются только явно указанные исторические блоки.
def call(block, contract, signature, args=""):
    return "eth_call", [{"to": contract, "data": selector(signature) + args}, hex(block)]


# Раскладываем ответ ABI на 32-байтовые слова с контролем размера.
def words(result, minimum=1):
    raw = result[2:]
    if len(raw) % 64 or len(raw) < minimum * 64:
        raise ValueError("Некорректный ответ ABI")
    return [int(raw[i:i + 64], 16) for i in range(0, len(raw), 64)]


# Список резервов on-chain исключает выведенные из пула активы.
def listed_assets(blocks):
    results = rpc_batch([call(b, AAVE_V3_POOL, "getReservesList()") for b in blocks])
    assets = {}
    for block, result in zip(blocks, results, strict=True):
        offset, count, *values = words(result, 2)
        if offset != 32 or count != len(values):
            raise ValueError("Пул вернул некорректный список резервов")
        assets[block] = ["0x" + f"{v:040x}" for v in values]
    return assets


# Исторический оракул разрешается на каждом блоке через AddressesProvider.
def prices_at(blocks):
    requests = [call(b, PROVIDER, "getPriceOracle()") for b in blocks]
    oracles  = dict(zip(blocks, ("0x" + f"{words(item)[0]:040x}" for item in rpc_batch(requests)), strict=True))
    listed   = listed_assets(blocks)
    requests = []
    pairs    = []
    for block, oracle in oracles.items():
        assets = listed[block]
        if not assets:
            continue
        args = f"{32:064x}{len(assets):064x}" + "".join(address_word(a) for a in assets)
        requests.append(call(block, oracle, "getAssetsPrices(address[])", args))
        pairs.append((block, assets))
    first_block = {oracle: b for b, oracle in reversed(list(oracles.items()))}
    units = dict(zip(first_block, rpc_batch([
        call(b, oracle, "BASE_CURRENCY_UNIT()") for oracle, b in first_block.items()
    ]), strict=True))
    units = {a: words(v)[0] for a, v in units.items()}
    rows  = []
    for (block, assets), result in zip(pairs, rpc_batch(requests), strict=True):
        offset, count, *values = words(result, 2)
        if offset != 32 or count != len(assets) or count != len(values):
            raise ValueError("Оракул вернул некорректный список цен")
        unit = units[oracles[block]]
        if unit != 10 ** 8:
            raise ValueError("Оракул использует неожиданную для Ethereum Core единицу цены")
        rows.extend((block, asset, price / unit if price > 0 else None)
                    for asset, price in zip(assets, values, strict=True))
    return pl.DataFrame(rows, schema={"block_number": pl.Int64, "asset": pl.String, "price_usd": pl.Float64}, orient="row")


# Сопоставляем балансы отдельных адресов и агрегат риска с ответами сети.
def verify(accounts, detail):
    calls = [call(block, AAVE_V3_POOL, "getUserAccountData(address)", address_word(user))
             for user, block in accounts.select("user", "state_block").iter_rows()]
    chain = [words(value, 6) for value in rpc_batch(calls)]
    accounts = accounts.with_columns(
        pl.Series("chain_collateral_usd", [v[0] / 1e8 for v in chain], dtype=pl.Float64),
        pl.Series("chain_debt_usd", [v[1] / 1e8 for v in chain], dtype=pl.Float64),
        pl.Series("chain_health_factor", [v[5] / 1e18 if v[1] else None for v in chain], dtype=pl.Float64),
    ).with_columns(
        (pl.col("collateral_usd") - pl.col("chain_collateral_usd")).alias("collateral_error_usd"),
        (pl.col("debt_usd") - pl.col("chain_debt_usd")).alias("debt_error_usd"),
        (pl.col("health_factor") - pl.col("chain_health_factor")).alias("hf_error"),
    )
    calls = [call(block, token, "scaledBalanceOf(address)", address_word(user))
             for user, token, block in detail.select("user", "token", "state_block").iter_rows()]
    chain = [words(value)[0] for value in rpc_batch(calls)]
    detail = detail.with_columns(pl.Series("chain_scaled", chain, dtype=pl.Int128)).with_columns(
        (pl.col("scaled") - pl.col("chain_scaled")).alias("scaled_error"))
    return accounts, detail


# Сохраняем независимый срез ликвидности, задолженности, ставок и параметров резервов.
def market_at(block, reserves):
    listed = listed_assets([block])[block]
    assets = reserves.filter((pl.col("init_block") <= block) & pl.col("asset").is_in(listed)).select(
        "asset", "a_token", "variable_debt", "decimals", "symbol")
    if assets.height != len(listed):
        raise ValueError("Справочник не покрывает активные резервы выбранного блока")
    args   = []
    for asset, a_token, debt in assets.select("asset", "a_token", "variable_debt").iter_rows():
        packed = address_word(asset)
        args.extend((
            call(block, AAVE_V3_POOL, "getReserveData(address)", packed),
            call(block, AAVE_V3_POOL, "getReserveNormalizedIncome(address)", packed),
            call(block, AAVE_V3_POOL, "getReserveNormalizedVariableDebt(address)", packed),
            call(block, asset, "balanceOf(address)", address_word(a_token)),
            call(block, a_token, "totalSupply()"),
            call(block, debt, "totalSupply()"),
        ))
    output = rpc_batch(args)
    names  = ["configuration_raw", "liquidity_rate_ray", "borrow_rate_ray", "income_index_ray",
              "debt_index_ray", "underlying_at_atoken_raw", "atoken_supply_raw", "variable_debt_raw"]
    rows = []
    for i in range(assets.height):
        reserve, income, debt, liquidity, supply, variable = map(words, output[6 * i:6 * i + 6])
        if len(reserve) < 8:
            raise ValueError("getReserveData вернул неожиданную историческую структуру")
        rows.append(tuple(str(x) for x in (reserve[0], reserve[2], reserve[4], income[0], debt[0],
                                           liquidity[0], supply[0], variable[0])))
    result = assets.hstack(pl.DataFrame(rows, schema=dict.fromkeys(names, pl.String), orient="row"))
    for signature, name in (("getVirtualUnderlyingBalance(address)", "virtual_underlying_raw"),
                            ("getReserveDeficit(address)", "chain_deficit_raw")):
        values = rpc_batch([call(block, AAVE_V3_POOL, signature, address_word(a)) for a in assets["asset"]],
                           optional_view=True)
        result = result.with_columns(pl.Series(name, [str(words(v)[0]) if v is not None else None for v in values],
                                               dtype=pl.String))
    return result.with_columns(pl.lit(block).alias("state_block")).join(
        prices_at([block]).rename({"block_number": "state_block"}), on=["asset", "state_block"], how="left")
