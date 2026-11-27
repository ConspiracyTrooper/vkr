"""Регрессии в границах наблюдения и декодировании покрытия дефицита."""

import asyncio
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import polars as pl

from aave_sim.etl import cli, sources
from aave_sim.etl.cli import clip_exposures, deficit_changes, observed_flows
from aave_sim.etl.decode import RAY, decode_pool, topic
from aave_sim.etl.sources import empty_logs
from aave_sim.etl.state import (V35, V36, account_states, balance_changes, exposures, modern_balance,
                                old_gho_balance, positions_at, token_units, user_modes)


class ETLTests(unittest.TestCase):
    # Пустой ответ успешной выгрузки создаёт файл. После потери или усечения файла чтение завершается ошибкой.
    def test_log_inventory(self):
        with TemporaryDirectory() as folder:
            root   = Path(folder)
            client = AsyncMock()
            for name in (*sources.LOG_STREAMS, "provider"):
                asyncio.run(sources.collect(client, root / name, 10, 11, [sources.PROVIDER]))
            counts = dict.fromkeys((*sources.LOG_STREAMS, "provider"), 0)
            sources.verify_part(root, {"log_rows": counts})
            with self.assertRaisesRegex(ValueError, "число логов tokens"):
                sources.verify_part(root, {"log_rows": counts | {"tokens": 1}})
            (root / "tokens" / "logs.parquet").unlink()
            with self.assertRaises(FileNotFoundError):
                sources.logs_at(root / "tokens", 10, 11)
            with self.assertRaises(FileNotFoundError):
                sources.verify_part(root, {})

    # Полная сборка до запуска рынка должна публиковать читаемые таблицы, включая пустые состояния.
    def test_build_before_first_pool_event(self):
        with TemporaryDirectory() as folder:
            root  = Path(folder)
            paths = {name: root / name for name in sources.LEGACY}
            for name, path in paths.items():
                path.mkdir()
                if name != "blocks":
                    empty_logs().write_parquet(path / "logs.parquet")
            lo = sources.START
            pl.DataFrame({"number": [lo, lo + 1], "timestamp": [b"\x01", b"\x0d"],
                          "base_fee_per_gas": [b"\x01"] * 2}).write_parquet(paths["blocks"] / "blocks.parquet")
            args = SimpleNamespace(start=lo, end=lo + 1, validation_from=None, test_from=None,
                                   out=root / "result", checkpoint=[], prices=[])
            with patch.object(sources, "LEGACY", paths), patch.object(sources, "API", root / "api"), \
                    patch.object(cli, "OLD_PRICES", root / "absent-prices"):
                cli.build(args)
            self.assertEqual(pl.read_parquet(args.out / "decision_states/*.parquet").schema["emode"], pl.Int64)
            self.assertEqual(pl.read_parquet(args.out / "observed_flows_daily.parquet").height, 0)
            self.assertEqual(pl.read_parquet(args.out / "reserves.parquet").height, 0)
            self.assertTrue((args.out / f"checkpoint_{lo - 1}_accounts.parquet").is_file())

    # Проверяем добровольное действие позиции через управляющего и последний режим до блока решения.
    def test_mode_decisions_without_holdings(self):
        events = pl.DataFrame({
            "position": ["owner"] * 3, "tx_from": ["manager"] * 3, "block_number": [5, 5, 8],
            "log_index": [2, 1, 1], "tx_index": [0] * 3, "tx_hash": ["a", "a", "b"],
            "time": [datetime(2025, 1, 1)] * 3, "event": ["UserEModeSet"] * 3, "value": [43, 1, 0],
        })
        empty = events.clear().lazy().with_columns(pl.lit(None, dtype=pl.String).alias(c)
                                                   for c in ("caller", "liquidator", "target", "initiator"))
        roles = cli.roles(empty, empty, empty, events.lazy()).collect()
        self.assertEqual(roles.select("user", "role", "voluntary").rows(), [("owner", "emode_user", True)] * 3)
        query = pl.DataFrame({"user": ["owner"] * 3, "state_block": [4, 7, 8]})
        self.assertEqual(user_modes(query, events)["emode"].to_list(), [0, 43, 0])

    # Одинаковый день, резерв и действие должны дать отдельный объём для каждого периода.
    def test_daily_flows_across_splits(self):
        args   = SimpleNamespace(validation_from=11, test_from=12)
        volume = pl.DataFrame({"block_number": [10, 11, 12], "time": [datetime(2025, 1, 1)] * 3,
                               "event": ["Supply"] * 3, "reserve": ["a"] * 3, "amount": [2., 3., 5.],
                               "amount_raw": ["2", "3", "5"]})
        empty  = volume.clear().select("time", "block_number", pl.col("reserve").alias("debt_asset"),
                                       pl.col("reserve").alias("collateral_asset"),
                                       pl.col("amount").alias("debt_to_cover"), pl.col("amount_raw").alias("debt_to_cover_raw"),
                                       pl.col("amount").alias("collateral_seized"), pl.col("amount_raw").alias("collateral_seized_raw"))
        prices = pl.DataFrame({"asset": ["a"], "block_number": [9], "price_usd": [1.]})
        assets = pl.DataFrame({"asset": ["a"], "symbol": ["A"]})
        flows  = observed_flows(volume.lazy(), empty.lazy(), volume.clear(), prices, assets, pl.lit(True), args)
        self.assertEqual(dict(flows.select("split", "volume_raw").rows()), {"train": 2, "validation": 3, "test": 5})

    # Нулевой базовый порог, точность среднего LT и переходы версий влияют на сторону границы HF=1.
    def test_historical_collateral_and_health(self):
        detail = pl.DataFrame({
            "user": ["u"] * 4, "state_block": [V35 - 1] * 4, "token_kind": ["a", "a", "a", "variable_debt"],
            "scaled": [1] * 4, "is_collateral": [True, True, True, False], "price_lag_blocks": [0] * 4,
            "lt": [0.825, 0.76, 0., 0.], "liquidation_threshold": [0.825, 0.76, 0., 0.],
            "usd": [1., 2., 5., 2.3449], "usd_base": [100000000, 200000000, 500000000, 234490000],
        })
        for block, collateral, hf in ((V35 - 1, 3., 0.9999573542581773), (V35, 3., 1.0000426457418226),
                                      (V36, 8., 1.0000426457418226)):
            rows  = detail.with_columns(pl.lit(block, dtype=pl.Int64).alias("state_block"))
            query = rows.select("user", "state_block").unique().with_columns(pl.lit(0).alias("emode"))
            state = account_states(query, rows).row(0, named=True)
            self.assertEqual(state["supply_usd"], 8.)
            self.assertEqual(state["collateral_usd"], collateral)
            self.assertAlmostEqual(state["health_factor"], hf, places=14)
        self.assertEqual(token_units(1, "a", V35 - 1, 0, 3 * RAY // 2, 0), 2)
        self.assertEqual(token_units(1, "a", V35, 0, 3 * RAY // 2, 0), 1)
        self.assertEqual(token_units(1, "variable_debt", V35, 0, 3 * RAY // 2, 0), 2)

    # Первый тест ловит различия ceil/floor, включая погашение до нуля.
    def test_versioned_rounding_and_gho_discount(self):
        index = 4 * RAY // 3
        for kind, bias in (("a", 0), ("variable_debt", RAY - 1)):
            for previous in range(10):
                for expected in range(10):
                    principal = (expected * index + bias) // RAY - (previous * index + bias) // RAY
                    self.assertEqual(modern_balance(previous, principal, index, kind), expected)
        self.assertEqual(old_gho_balance(1000, RAY, 0, 11 * RAY // 10, 80), 982)
        self.assertEqual(old_gho_balance(1000, RAY, -1080, 11 * RAY // 10, 80), 0)

    # Одноатомная позиция не создаёт интервал. Перевод открывает позицию получателю с B+1.
    def test_exposure_and_previous_block(self):
        origin = datetime(2025, 1, 1)
        blocks = pl.DataFrame({"block_number": list(range(100, 107)),
                               "time": [origin + timedelta(seconds=12 * i) for i in range(7)]})
        delta = pl.DataFrame(
            [("a", 100, 10), ("a", 103, -10), ("b", 103, 10),
             ("c", 104, 100), ("c", 104, -100)],
            schema={"user": pl.String, "block_number": pl.Int64, "delta_scaled": pl.Int128},
            orient="row").with_columns(pl.lit("token").alias("token"), pl.lit("asset").alias("reserve"),
                                       pl.lit("a").alias("token_kind"))
        changes  = balance_changes(delta)
        args     = SimpleNamespace(start=101, end=106, validation_from=102, test_from=104)
        episodes = clip_exposures(exposures(changes), blocks, args)
        self.assertEqual(
            sorted(episodes.select("user", "start_block", "end_block", "split", "exposure_seconds").rows()),
            [("a", 101, 102, "train", 12), ("a", 102, 104, "validation", 24),
             ("b", 104, 106, "test", 24)],
        )
        query = pl.DataFrame({"user": ["a", "b", "b"], "state_block": [102, 102, 103]})
        self.assertEqual(sorted(positions_at(query, changes).select("user", "state_block", "scaled").rows()),
                         [("a", 102, 10), ("b", 103, 10)])

    # DeficitCovered: caller лежит в первом слове, сумма во втором.
    def test_deficit_abi_and_outstanding(self):
        asset  = bytes.fromhex("11" * 20)
        user   = bytes.fromhex("22" * 20)
        amount = lambda n: n.to_bytes(32, "big")
        logs   = empty_logs().clear().schema
        shared = {"block_number": 5, "transaction_index": 1, "transaction_hash": b"\x00" * 32,
                  "block_hash": b"\x00" * 32, "address": asset, "topic3": None,
                  "time": datetime(2025, 1, 1)}
        rows = [
            shared | {"log_index": 0, "topic0": topic("DeficitCreated(address,address,uint256)"),
                      "topic1": user.rjust(32, b"\x00"), "topic2": asset.rjust(32, b"\x00"), "data": amount(100)},
            shared | {"log_index": 1, "topic0": topic("DeficitCovered(address,address,uint256)"),
                      "topic1": asset.rjust(32, b"\x00"), "topic2": None,
                      "data": user.rjust(32, b"\x00") + amount(30)},
        ]
        frame = pl.DataFrame(rows, schema=dict(logs) | {"time": pl.Datetime})
        flags = decode_pool({"0x" + asset.hex(): 6}, frame)[4]
        events = deficit_changes(flags)
        self.assertEqual(events["outstanding_deficit_raw"].to_list(), [100, 70])
        self.assertEqual(events["counterparty"][1], "0x" + user.hex())


if __name__ == "__main__":
    unittest.main()
