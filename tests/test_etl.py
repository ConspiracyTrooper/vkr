"""Регрессии в границах наблюдения и декодировании покрытия дефицита."""

import unittest
from datetime import datetime, timedelta
from types import SimpleNamespace

import polars as pl

from aave_sim.etl.cli import clip_exposures, deficit_changes
from aave_sim.etl.decode import RAY, decode_pool, topic
from aave_sim.etl.sources import empty_logs
from aave_sim.etl.state import balance_changes, exposures, modern_balance, old_gho_balance, positions_at


class ETLTests(unittest.TestCase):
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
