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
from aave_sim.etl.decode import RAY, amount_cols, decode_pool, topic
from aave_sim.etl.sources import empty_logs
from aave_sim.etl.state import (V35, V36, account_states, balance_changes, exposures, modern_balance,
                                old_gho_balance, positions_at, token_units, user_modes)


class ETLTests(unittest.TestCase):
    # Явные цены перекрывают историю в том же блоке, будущие цены не входят в сборку.
    def test_price_file_priority(self):
        with TemporaryDirectory() as folder:
            base  = Path(folder) / "history.parquet"
            extra = Path(folder) / "rpc.parquet"
            frame = pl.DataFrame({"asset": ["a", "a"], "block_number": [10, 11], "price_usd": [1., 2.]})
            frame.write_parquet(base)
            frame.head(1).with_columns(pl.lit(3.).alias("price_usd")).write_parquet(extra)
            self.assertEqual(cli.load_prices([base, extra], 11).rows(), [("a", 10, 3.)])

    # Неизвестная точность резерва сохраняет сырую сумму и явно пропускает оценку в токенах.
    def test_missing_reserve_decimals(self):
        self.assertEqual(amount_cols("amount", [15, 20, 35], ["a", "b", "c"], {"a": 1, "b": None}),
                         {"amount_raw": ["15", "20", "35"], "amount": [1.5, None, None]})

    # Пустой ответ успешной выгрузки создаёт файл. После потери или усечения файла чтение завершается ошибкой.
    def test_log_inventory(self):
        with TemporaryDirectory() as folder:
            root   = Path(folder)
            client = AsyncMock()
            for name in (*sources.LOG_STREAMS, "provider"):
                asyncio.run(sources.collect(client, root / name, 10, 11, [sources.PROVIDER]))
            counts = dict.fromkeys((*sources.LOG_STREAMS, "provider"), 0)
            meta   = {"start": 10, "end": 11, "log_rows": counts}
            with self.assertRaises(FileNotFoundError):
                sources.verify_part(root, meta)
            (root / "blocks").mkdir()
            blocks = root / "blocks" / "blocks.parquet"
            pl.DataFrame({"number": [10, 10]}).write_parquet(blocks)
            with self.assertRaisesRegex(ValueError, "блок"):
                sources.verify_part(root, meta)
            pl.DataFrame({"number": [10, 11]}).write_parquet(blocks)
            sources.verify_part(root, meta)
            with self.assertRaisesRegex(ValueError, "число логов tokens"):
                sources.verify_part(root, meta | {"log_rows": counts | {"tokens": 1}})
            # Пулу с событиями нужен отдельный файл транзакций.
            log = pl.from_dicts([{"block_number": 10, "transaction_hash": b"a"}], schema=empty_logs().schema)
            log.write_parquet(root / "pool/logs.parquet")
            pool_meta = meta | {"log_rows": counts | {"pool": 1}}
            with self.assertRaisesRegex(FileNotFoundError, "transactions.parquet"):
                sources.verify_part(root, pool_meta)
            tx = pl.DataFrame({"hash": [b"b"], **{c: [b"x"] for c in sources.TX_CONTEXT}})
            tx.write_parquet(root / "pool/transactions.parquet")
            with self.assertRaisesRegex(ValueError, "контекст транзакций"):
                sources.verify_part(root, pool_meta)
            (root / "tokens" / "logs.parquet").unlink()
            with self.assertRaises(FileNotFoundError):
                sources.logs_at(root / "tokens", 10, 11)
            with self.assertRaises(FileNotFoundError):
                sources.verify_part(root, {"start": 10, "end": 11})

    # Полная сборка до запуска рынка должна публиковать читаемые таблицы, включая пустые состояния.
    def test_build_before_first_pool_event(self):
        with TemporaryDirectory() as folder:
            root  = Path(folder)
            paths = {name: root / name for name in sources.HISTORICAL_RAW}
            for name, path in paths.items():
                path.mkdir()
                if name != "blocks":
                    empty_logs().write_parquet(path / "logs.parquet")
            lo = sources.START
            pl.DataFrame({"number": [lo, lo + 1], "timestamp": [b"\x01", b"\x0d"],
                          "base_fee_per_gas": [b"\x01"] * 2}).write_parquet(paths["blocks"] / "blocks.parquet")
            args = SimpleNamespace(start=lo, end=lo + 1, validation_from=None, test_from=None,
                                   out=root / "result", checkpoint=[], prices=[])
            with patch.object(sources, "HISTORICAL_RAW", paths), patch.object(sources, "API", root / "api"), \
                    patch.object(cli, "ORACLE_PRICES", root / "absent-prices"):
                cli.build(args)
            self.assertEqual(pl.read_parquet(args.out / "decision_states/*.parquet").schema["emode"], pl.Int64)
            self.assertEqual(pl.read_parquet(args.out / "decision_events.parquet").schema["is_excluded_exploit"], pl.Boolean)
            self.assertEqual(pl.read_parquet(args.out / "observed_flows_daily.parquet").height, 0)
            self.assertEqual(pl.read_parquet(args.out / "reserves.parquet").height, 0)
            self.assertTrue((args.out / f"checkpoint_{lo - 1}_accounts.parquet").is_file())
            manifest = cli.json.loads((args.out / "manifest.json").read_text())
            self.assertEqual(manifest["protocol"]["excluded_addresses_count"], 10)
            self.assertEqual(manifest["protocol"]["excluded_addresses_file"], "data/external/excluded_addresses.json")

    # Частичный файл транзакций оставляет пустой контекст после левого соединения.
    def test_partial_pool_transactions(self):
        with TemporaryDirectory() as folder:
            pool = Path(folder)
            logs = pl.from_dicts([{"block_number": 10, "log_index": i, "transaction_hash": tx,
                                   "topic0": topic("UserEModeSet(address,uint8)"), "topic1": b"a" * 32,
                                   "data": b"\x00" * 32} for i, tx in enumerate([b"a", b"b"])],
                                 schema=empty_logs().schema)
            logs.write_parquet(pool / "logs.parquet")
            pl.DataFrame({"block_number": [10], "hash": [b"a"], "from": [b"sender"], "gas_used": [b"\x01"],
                          "effective_gas_price": [b"\x01"]}).write_parquet(pool / "transactions.parquet")
            src      = {"pool": pool, "tokens": pool / "tokens", "config": pool / "config"}
            blocks   = pl.DataFrame({"block_number": [10], "time": [datetime(2025, 1, 1)]})
            reserves = pl.DataFrame(schema=dict.fromkeys(("asset", "a_token", "stable_debt", "variable_debt"), pl.String)
                                           | {"decimals": pl.Int64})
            for name in ("tokens", "config"):
                src[name].mkdir()
                empty_logs().write_parquet(src[name] / "logs.parquet")
            with patch.object(cli, "block_scan", return_value=blocks.lazy()):
                with self.assertRaisesRegex(ValueError, "Неполный контекст транзакций пула"):
                    cli.decode([(10, 11, src)], reserves, pool)
            self.assertFalse((pool / "10").exists())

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

        # Первое действие может предшествовать окну; у нового адреса в блоке B возраст ещё неизвестен.
        newcomer = events.tail(1).with_columns(pl.lit("new").alias("position"))
        tables   = dict.fromkeys(("actions", "liquidations", "flash_loans"), empty)
        tables["user_flags"]     = pl.concat([events, newcomer]).lazy()
        tables["balance_deltas"] = pl.DataFrame({"user": ["owner"], "block_number": [4]}).lazy()
        blocks = pl.DataFrame({"block_number": [4, 5, 7, 8], "time": [
            datetime(2025, 1, 1) + timedelta(seconds=12 * b) for b in (4, 5, 7, 8)]})
        args   = SimpleNamespace(validation_from=7, test_from=8)
        result = cli.decision_events(tables, blocks, pl.col("block_number") == 8, args,
                                     excluded=frozenset({"owner"})).collect()
        self.assertEqual(sorted(result.select("user", "state_block", "split", "age_seconds", "is_excluded_exploit").rows()),
                         [("new", 7, "test", None, False), ("owner", 7, "test", 36, True)])

    # Одинаковый день, резерв и действие должны дать отдельный объём для каждого периода.
    def test_daily_flows_across_splits(self):
        args   = SimpleNamespace(validation_from=11, test_from=12)
        volume = pl.DataFrame({
            "block_number": [10, 11, 12], "tx_index": [0, 0, 0], "tx_hash": ["t1", "t2", "t3"],
            "time": [datetime(2025, 1, 1)] * 3, "event": ["Supply"] * 3, "reserve": ["a"] * 3,
            "position": ["u"] * 3, "caller": ["u"] * 3, "tx_from": ["u"] * 3,
            "amount": [2., 3., 5.], "amount_raw": ["2", "3", "5"],
        })
        empty  = volume.clear().select("time", "block_number", pl.col("reserve").alias("debt_asset"),
                                       pl.col("reserve").alias("collateral_asset"),
                                       pl.col("amount").alias("debt_to_cover"), pl.col("amount_raw").alias("debt_to_cover_raw"),
                                       pl.col("amount").alias("collateral_seized"), pl.col("amount_raw").alias("collateral_seized_raw"))
        prices = pl.DataFrame({"asset": ["a"], "block_number": [9], "price_usd": [1.]})
        assets = pl.DataFrame({"asset": ["a"], "symbol": ["A"]})
        flows  = observed_flows(volume.lazy(), empty.lazy(), volume.clear(), prices, assets, pl.lit(True), args)
        self.assertEqual(dict(flows.select("split", "gross_volume_raw").rows()), {"train": 2, "validation": 3, "test": 5})
        self.assertEqual(dict(flows.select("split", "net_persistent_volume_raw").rows()), {"train": 2, "validation": 3, "test": 5})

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

    # Флаг --use-protocol подставляет границы протокола и запрещает смешивание с ручными.
    def test_cli_use_protocol_flag(self):
        captured = {}
        def fake_build(args):
            captured["validation_from"] = args.validation_from
            captured["test_from"]       = args.test_from

        with TemporaryDirectory() as folder:
            out = str(Path(folder) / "out")
            argv_ok = ["etl", "build", "--start", "16494436", "--end", "26371184", "--use-protocol", "--out", out]
            with patch("sys.argv", argv_ok), patch.object(cli, "build", side_effect=fake_build):
                cli.main()
            self.assertEqual(captured, {"validation_from": 23_479_244, "test_from": 25_096_820})
            argv_bad = argv_ok + ["--validation-from", "20000000"]
            with patch("sys.argv", argv_bad), self.assertRaises(SystemExit):
                cli.main()

    # Операции через WETHGateway и RepayWithCollateral относятся к position с voluntary=True и флагами адаптера.
    def test_roles_position_unit_and_adapters(self):
        t0        = datetime(2025, 10, 10, 21, 0, 0)
        weth_gw   = "0xd01607c3c5ecaba394d8be377a08590149325722"
        repay_col = "0x35bb522b102326ea3f1141661df4626c87000e3e"
        custom_rt = "0x9999999999999999999999999999999999999999"
        alice     = "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        bob       = "0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        carol     = "0xcccccccccccccccccccccccccccccccccccccccc"

        actions = pl.DataFrame({
            "block_number": [100, 100, 100, 101, 102, 102],
            "log_index":    [1, 2, 3, 1, 1, 2],
            "tx_index":     [0, 1, 1, 0, 0, 1],
            "tx_hash":      ["tx1", "tx2", "tx2", "tx3", "tx4", "tx9"],
            "time":         [t0] * 6,
            "event":        ["Supply", "Withdraw", "Repay", "Borrow", "Withdraw", "Withdraw"],
            "position":     [alice, repay_col, bob, carol, alice, weth_gw],
            "caller":       [weth_gw, repay_col, repay_col, custom_rt, alice, weth_gw],
            "tx_from":      [alice, custom_rt, custom_rt, bob, custom_rt, alice],
        })
        flags = pl.DataFrame({
            "block_number": [100, 100, 103, 104],
            "log_index":    [1, 4, 1, 1],
            "tx_index":     [1, 1, 0, 0],
            "tx_hash":      ["tx2", "tx2", "tx5", "tx6"],
            "time":         [t0] * 4,
            "event":        ["CollateralEnabled", "CollateralDisabled", "CollateralEnabled", "CollateralDisabled"],
            "position":     [repay_col, repay_col, alice, bob],
            "tx_from":      [custom_rt, custom_rt, alice, custom_rt],
        })
        liq = pl.DataFrame({
            "block_number": [105], "log_index": [1], "tx_index": [0], "tx_hash": ["tx7"], "time": [t0],
            "position": [bob], "liquidator": [carol], "tx_from": [carol],
        })
        flash = pl.DataFrame({
            "block_number": [106], "log_index": [1], "tx_index": [0], "tx_hash": ["tx8"], "time": [t0],
            "initiator": [carol], "target": [custom_rt], "tx_from": [carol],
        })

        result = cli.roles(actions.lazy(), liq.lazy(), flash.lazy(), flags.lazy()).collect()
        by_tx  = {(r["tx_hash"], r["role"]): r for r in result.iter_rows(named=True)}

        # WETHGateway Supply: добровольное действие alice, via_adapter=True, via_contract=False.
        r1 = by_tx[("tx1", "supplier")]
        self.assertEqual((r1["user"], r1["voluntary"], r1["caller"], r1["via_adapter"], r1["via_contract"], r1["adapter_kind"]),
                         (alice, True, weth_gw, True, False, "weth_gateway"))

        # RepayWithCollateral Repay + Withdraw (даже через смарт-кошелёк tx_from != bob): оба привязаны к bob.
        r2 = by_tx[("tx2", "repayer")]
        self.assertEqual((r2["user"], r2["voluntary"], r2["caller"], r2["via_adapter"], r2["via_contract"], r2["adapter_kind"]),
                         (bob, True, repay_col, True, True, "repay_with_collateral"))
        r2_wd = by_tx[("tx2", "withdrawer")]
        self.assertEqual((r2_wd["user"], r2_wd["voluntary"], r2_wd["caller"], r2_wd["via_adapter"], r2_wd["adapter_kind"]),
                         (bob, True, repay_col, True, "repay_with_collateral"))

        # WETHGateway Withdraw переатрибутируется на tx_from (alice) с via_adapter=True.
        r9 = by_tx[("tx9", "withdrawer")]
        self.assertEqual((r9["user"], r9["voluntary"], r9["caller"], r9["via_adapter"], r9["via_contract"], r9["adapter_kind"]),
                         (alice, True, weth_gw, True, False, "weth_gateway"))

        # Неизвестный роутер: adapter_kind='other_adapter', via_contract=True (подписал bob).
        r3 = by_tx[("tx3", "borrower")]
        self.assertEqual((r3["user"], r3["voluntary"], r3["via_adapter"], r3["via_contract"], r3["adapter_kind"]),
                         (carol, True, True, True, "other_adapter"))

        # Withdraw через внешний контракт: caller==position (via_adapter=False), но tx_from!=position (via_contract=True).
        r4 = by_tx[("tx4", "withdrawer")]
        self.assertEqual((r4["user"], r4["voluntary"], r4["via_adapter"], r4["via_contract"], r4["adapter_kind"]),
                         (alice, True, False, True, None))

        # CollateralEnabled / CollateralDisabled: voluntary=True на позиции; технические флаги адаптера отфильтрованы.
        self.assertEqual(by_tx[("tx5", "collateral_enabler")]["voluntary"], True)
        self.assertEqual(by_tx[("tx6", "collateral_disabler")]["via_contract"], True)
        self.assertNotIn(("tx2", "collateral_enabler"), by_tx)
        self.assertNotIn(("tx2", "collateral_disabler"), by_tx)

        # Ликвидации и флеш-займы сохраняют прежнюю семантику voluntary.
        self.assertEqual((by_tx[("tx7", "liquidator")]["user"], by_tx[("tx7", "liquidator")]["voluntary"]), (carol, True))
        self.assertEqual((by_tx[("tx7", "liquidated")]["user"], by_tx[("tx7", "liquidated")]["voluntary"]), (bob, False))
        self.assertEqual((by_tx[("tx8", "flash_initiator")]["user"], by_tx[("tx8", "flash_initiator")]["voluntary"]), (carol, True))
        self.assertEqual((by_tx[("tx8", "flash_receiver")]["user"], by_tx[("tx8", "flash_receiver")]["voluntary"]), (custom_rt, False))

        # Адаптеры не попадают в user для обычных операций.
        self.assertNotIn(weth_gw, result["user"].to_list())
        self.assertNotIn(repay_col, result["user"].to_list())

    # Неттинг отделяет MEVRoundtrip в observed_flows и классифицирует составные стратегии в tx_decisions.
    def test_tx_netting_mev_and_compositions(self):
        t0        = datetime(2025, 10, 10, 12, 0, 0)
        repay_col = "0x35bb522b102326ea3f1141661df4626c87000e3e"
        alice     = "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        bob       = "0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        bot       = "0xdddddddddddddddddddddddddddddddddddddddd"

        # 1) tx_mev: MEV round-trip Supply 100000 + Withdraw 100000 в одном резерве (net=0).
        # 2) tx_loop: LeverageLoop (Supply WETH 10 + Borrow USDC 20000).
        # 3) tx_del: Deleverage через RepayWithCollateral (Withdraw WETH 5 на адаптере + Repay USDC 10000 на bob).
        # 4) tx_cswap: CollateralSwap (Withdraw WETH 2 + Supply WBTC 0.1).
        # 5) tx_dswap: DebtSwap (Repay USDC 5000 + Borrow USDT 5000).
        rows = [
            (100, 0, "tx_mev",   t0, "Supply",   "weth", bot,       bot,       bot,   100000.0, "100000"),
            (100, 0, "tx_mev",   t0, "Withdraw", "weth", bot,       bot,       bot,   100000.0, "100000"),
            (101, 0, "tx_loop",  t0, "Supply",   "weth", alice,     alice,     alice,     10.0, "10"),
            (101, 0, "tx_loop",  t0, "Borrow",   "usdc", alice,     alice,     alice,  20000.0, "20000"),
            (102, 0, "tx_del",   t0, "Withdraw", "weth", repay_col, repay_col, bob,        5.0, "5"),
            (102, 0, "tx_del",   t0, "Repay",    "usdc", bob,       repay_col, bob,    10000.0, "10000"),
            (103, 0, "tx_cswap", t0, "Withdraw", "weth", alice,     alice,     alice,      2.0, "2"),
            (103, 0, "tx_cswap", t0, "Supply",   "wbtc", alice,     alice,     alice,      1.0, "1"),
            (104, 0, "tx_dswap", t0, "Repay",    "usdc", bob,       bob,       bob,     5000.0, "5000"),
            (104, 0, "tx_dswap", t0, "Borrow",   "usdt", bob,       bob,       bob,     5000.0, "5000"),
        ]
        actions = pl.DataFrame(rows, schema=[
            "block_number", "tx_index", "tx_hash", "time", "event", "reserve",
            "position", "caller", "tx_from", "amount", "amount_raw",
        ], orient="row")
        # Добавляем чистый UserEModeSet в отдельном tx и дублирующий в tx_loop (не должен создавать вторую строку).
        flags = pl.DataFrame({
            "block_number": [101, 105], "log_index": [9, 1], "tx_index": [0, 0],
            "tx_hash": ["tx_loop", "tx_emode"], "time": [t0, t0],
            "event": ["UserEModeSet", "UserEModeSet"], "position": [alice, alice], "tx_from": [alice, alice],
        })
        blocks = pl.DataFrame({"block_number": list(range(99, 106)),
                               "time": [t0 + timedelta(seconds=12 * i) for i in range(7)]})
        prices = pl.DataFrame({
            "asset": ["weth", "usdc", "wbtc", "usdt"],
            "block_number": [99] * 4,
            "price_usd": [3000.0, 1.0, 60000.0, 1.0],
        })
        reserves = pl.DataFrame({"asset": ["weth", "usdc", "wbtc", "usdt"], "symbol": ["WETH", "USDC", "WBTC", "USDT"]})
        args     = SimpleNamespace(validation_from=102, test_from=105)

        dec = cli.tx_decisions(actions.lazy(), flags.lazy(), blocks, prices, pl.lit(True), args).collect()
        by_tx = {r["tx_hash"]: r for r in dec.iter_rows(named=True)}

        # MEV round-trip полностью исключён из tx_decisions.
        self.assertNotIn("tx_mev", by_tx)
        self.assertEqual(by_tx["tx_loop"]["action_type"],  "LeverageLoop")
        self.assertEqual(by_tx["tx_del"]["action_type"],   "Deleverage")
        self.assertEqual(by_tx["tx_del"]["user"],          bob)
        self.assertEqual(by_tx["tx_del"]["adapter_kind"],  "repay_with_collateral")
        self.assertEqual(by_tx["tx_cswap"]["action_type"], "CollateralSwap")
        self.assertEqual(by_tx["tx_dswap"]["action_type"], "DebtSwap")
        self.assertEqual(by_tx["tx_emode"]["action_type"], "UserEModeSet")
        self.assertEqual(dec.height, 5)

        # В observed_flows gross включает MEV round-trip (100010 WETH), а net_persistent — только 10 WETH.
        empty_liq = pl.DataFrame(schema={
            "block_number": pl.Int64, "time": pl.Datetime, "debt_asset": pl.String, "collateral_asset": pl.String,
            "debt_to_cover": pl.Float64, "debt_to_cover_raw": pl.String,
            "collateral_seized": pl.Float64, "collateral_seized_raw": pl.String,
        })
        empty_def = pl.DataFrame(schema={
            "block_number": pl.Int64, "time": pl.Datetime, "event": pl.String,
            "reserve": pl.String, "amount": pl.Float64, "amount_raw": pl.String,
        })
        flows = observed_flows(actions.lazy(), empty_liq.lazy(), empty_def, prices, reserves, pl.lit(True), args)
        weth_train_supply = flows.filter(
            (pl.col("split") == "train") & (pl.col("reserve") == "weth") & (pl.col("event") == "Supply")
        ).row(0, named=True)
        self.assertEqual(weth_train_supply["gross_volume_raw"], 100010)
        self.assertEqual(weth_train_supply["net_persistent_volume_raw"], 10)
        self.assertAlmostEqual(weth_train_supply["gross_volume_usd"], 100010 * 3000.0)
        self.assertAlmostEqual(weth_train_supply["net_persistent_volume_usd"], 10 * 3000.0)


if __name__ == "__main__":
    unittest.main()
