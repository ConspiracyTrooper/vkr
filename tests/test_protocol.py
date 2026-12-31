"""Проверки единого протокола эксперимента, стресс-эпизодов и списка исключений."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from aave_sim.protocol import (EXCLUDED_ADDRESSES_PATH, HISTORY_END_BLOCK, STRESS_EPISODES,
                               TEST_FROM_BLOCK, TEST_FROM_DATE, TRAIN_START_BLOCK,
                               TRAIN_START_DATE, VALIDATION_FROM_BLOCK, VALIDATION_FROM_DATE,
                               load_excluded_addresses, protocol_manifest, split_for_date)


class ProtocolTests(unittest.TestCase):
    # Границы строго упорядочены, а ни один стресс-эпизод не разрезан границей выборок.
    def test_split_ordering_and_intact_episodes(self):
        self.assertLess(TRAIN_START_DATE, VALIDATION_FROM_DATE)
        self.assertLess(VALIDATION_FROM_DATE, TEST_FROM_DATE)
        self.assertLess(TRAIN_START_BLOCK, VALIDATION_FROM_BLOCK)
        self.assertLess(VALIDATION_FROM_BLOCK, TEST_FROM_BLOCK)
        self.assertLess(TEST_FROM_BLOCK, HISTORY_END_BLOCK)

        # Начало и конец каждого стресс-эпизода обязаны попадать в одну и ту же выборку.
        by_split = {"train": set(), "validation": set(), "test": set()}
        for ep in STRESS_EPISODES:
            start_split = split_for_date(ep["start"])
            end_split   = split_for_date(ep["end"])
            self.assertEqual(start_split, ep["split"], ep["id"])
            self.assertEqual(end_split, ep["split"], ep["id"])
            by_split[ep["split"]].add(ep["kind"])

        # В валидации и тесте представлены оба класса шоков: ценовые и неценовые.
        self.assertIn("price_shock", by_split["validation"])
        self.assertIn("bank_run", by_split["validation"])
        self.assertIn("price_shock", by_split["test"])
        self.assertIn("governance_freeze", by_split["test"])

    # Штатный файл исключений содержит подтверждённые адреса KelpDAO и Binance в каноническом формате.
    def test_excluded_addresses_file(self):
        excluded = load_excluded_addresses(EXCLUDED_ADDRESSES_PATH)
        self.assertEqual(len(excluded), 10)
        for expected in (
            "0x1f4c1c2e610f089d6914c4448e6f21cb0db3adef",  # Kelp DAO Exploiter 3
            "0x8d11aeac74267dd5c56d371bf4ae1afa174c2d49",  # Kelp DAO Exploiter 6
            "0x8d53903625b8e839b9df4bd28b0efb1cd6b8639a",  # Binance Hot Wallet Exploiter
        ):
            self.assertIn(expected, excluded)
        manifest = protocol_manifest(EXCLUDED_ADDRESSES_PATH)
        self.assertEqual(manifest["excluded_addresses_count"], 10)
        self.assertEqual(manifest["excluded_addresses_file"], "data/external/excluded_addresses.json")
        self.assertEqual(len(manifest["excluded_addresses_sha256"]), 64)

    # Некорректный адрес в JSON останавливает загрузку до запуска ETL.
    def test_invalid_excluded_address_rejected(self):
        with TemporaryDirectory() as folder:
            bad = Path(folder) / "bad.json"
            bad.write_text(json.dumps({"incidents": [{"addresses": [{"address": "0x1234"}]}]}))
            with self.assertRaisesRegex(ValueError, "Некорректный Ethereum-адрес"):
                load_excluded_addresses(bad)


if __name__ == "__main__":
    unittest.main()
