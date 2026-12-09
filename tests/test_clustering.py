"""Проверки временных границ и обработки нулей в модели типов Aave."""

import json
import unittest
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import polars as pl

from aave_sim.cluster_profiles import COUNTS, VOLUMES, quarter_clock, sunday_states
from aave_sim.clustering import HISTORY, fit, fit_probabilities, matrix, mean_by_type, memberships, run, targets


class ClusterTest(unittest.TestCase):
    # Первый и последний блоки квартала обычно отстоят от полуночи на несколько секунд.
    def test_complete_quarter(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            pl.DataFrame({"block_number": [1, 2], "time": [datetime(2025, 1, 1, 0, 0, 8),
                         datetime(2025, 3, 31, 23, 59, 54)]}).write_parquet(root / "blocks.parquet")
            bounds = {"before_start_time": "2024-12-31T23:59:56", "end_time": "2025-04-01T00:00:06"}
            (root / "manifest.json").write_text(json.dumps(bounds))
            self.assertEqual(quarter_clock(root)["quarter"].to_list(), [date(2025, 1, 1)] * 2)
            for change in ({"end_time": "2025-03-31T23:59:59"}, {"before_start_time": "2025-01-01T00:00:00"}, {}):
                (root / "manifest.json").write_text(json.dumps(bounds | change if change else {}))
                with self.assertRaisesRegex(ValueError, "полного квартала"):
                    quarter_clock(root)

    # Учитываем последний лог воскресного блока, переносим состояние через неделю без событий.
    def test_sunday_closes(self):
        changes = pl.DataFrame({"user": ["a", "a", "a", "b"], "block_number": [10, 4, 10, 25],
                                "log_index": [2, 0, 1, 0], "scaled": [0, 8, 3, 5]})
        closes  = pl.DataFrame({"block_number": [9, 10, 20, 30]})
        states  = sunday_states(changes.lazy(), closes, "user", ["block_number", "log_index"])
        self.assertEqual([dict(s.select("user", "scaled").rows()) for s in states],
                         [{"a": 8}, {"a": 0}, {"a": 0}, {"a": 0, "b": 5}])

    # При совпадении центров нечёткая модель делит вес только между точными совпадениями.
    def test_membership(self):
        squared = np.array([[0, 0, 4], [1, 2, 4]], dtype=float)
        np.testing.assert_allclose(memberships(squared, "fuzzy"), [[0.5, 0.5, 0], [4/7, 2/7, 1/7]])
        np.testing.assert_equal(memberships(squared, "hard"), [[1, 0, 0], [1, 0, 0]])

    # Повторяющиеся профили не дают выбрать больше различных центров, чем есть точек.
    def test_too_few_distinct_profiles(self):
        x     = np.array([[0.], [1.], [1.]])
        norms = x**2
        for method in ("hard", "fuzzy"):
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "Меньше 3 различных профилей"):
                fit(x, norms, 3, method, 17)

    # При исчерпании лимита незавершённый старт не участвует в выборе модели.
    def test_convergence_required(self):
        x     = np.array([[0.], [1.], [5.], [8.], [9.]])
        norms = x**2
        for method in ("hard", "fuzzy"):
            with self.subTest(method=method):
                with patch("aave_sim.clustering.MAX_ITERATIONS", 1), self.assertRaisesRegex(RuntimeError, "не сошлись"):
                    fit(x, norms, 2, method, 17)
                self.assertLess(fit(x, norms, 2, method, 17)[3], 0.001)

    # При известной смеси восстанавливаем вероятности без повторного сглаживания весами.
    def test_calibration(self):
        weights = np.array([[0.9, 0.1], [0.2, 0.8], [0.5, 0.5]])
        rates   = np.array([[0.1], [0.9]])
        np.testing.assert_allclose(fit_probabilities(weights, weights @ rates), rates, atol=1e-6)

    # Бесконечная оценка USD пропускается так же, как неизвестная цена.
    def test_nonfinite_volume(self):
        amounts = np.array([[10.], [np.inf], [np.nan]])
        np.testing.assert_equal(mean_by_type(np.ones((3, 1)), amounts), [[10.]])
        frame   = pl.DataFrame(dict(zip(VOLUMES, [[10.], [np.inf], [np.nan], [None]])))
        np.testing.assert_allclose(np.expm1(matrix(frame, ["priced_turnover"])), [[10.]])

    # Один адрес исчезает, другой действует без известной цены, третий пропускает квартал.
    def test_exact_next_quarter(self):
        quarters = [date(2024, 10, 1)] * 3 + [date(2025, 1, 1), date(2025, 4, 1)]
        fields   = {c: [0, 0, 0, 0, 0] for c in COUNTS + VOLUMES}
        fields["n_supply"]   = [0, 0, 0, 1, 1]
        fields["usd_supply"] = [0, 0, 0, None, 7]
        fields["usd_repay"]  = [0., 0., 0., float("inf"), 0.]
        frame = pl.DataFrame({"user": ["a", "b", "c", "b", "c"], "quarter": quarters, **fields})
        indices, effective, flags, usd = targets(frame)
        np.testing.assert_equal(indices, [0, 1, 2, 3])
        self.assertEqual(effective[0], np.datetime64("2025-01-01"))
        np.testing.assert_equal(flags[:3, 0], [False, True, False])
        np.testing.assert_equal(flags[:3, -1], [True, False, True])
        np.testing.assert_allclose(usd[:3, 0], [0, np.nan, 0], equal_nan=True)
        self.assertTrue(np.isnan(usd[1, -1]))

    # Отсутствие всего квартала в данных не даёт отрицательных примеров по каждому адресу.
    def test_unobserved_quarter_has_no_targets(self):
        periods = [date(2024, 10, 1), date(2025, 4, 1), date(2025, 7, 1)]
        fields  = {c: [0, 1, 1] for c in COUNTS + VOLUMES}
        frame   = pl.DataFrame({"user": ["a"] * 3, "quarter": periods, **fields})
        indices, effective, flags, usd = targets(frame)
        np.testing.assert_equal(indices, [1])
        np.testing.assert_equal(effective, [np.datetime64("2025-07-01")])
        np.testing.assert_equal(flags, [[True, True, True, True, False]])
        np.testing.assert_equal(usd, [[1, 1, 1, 1]])

    # Ни модель, ни отчёт нельзя опубликовать по неполному валидационному году.
    def test_incomplete_validation(self):
        periods = [date(2024, 10, 1), date(2025, 1, 1), date(2025, 7, 1), date(2025, 10, 1)]
        fields  = {c: [0] * 4 for c in COUNTS + VOLUMES}
        frame   = pl.DataFrame({"user": ["a"] * 4, "quarter": periods, **fields})
        with TemporaryDirectory() as folder, patch("aave_sim.clustering.OUT", Path(folder)):
            frame.write_parquet(Path(folder) / "profiles.parquet")
            with self.assertRaisesRegex(ValueError, "все четыре квартала"):
                run()

    # История содержит только предшествующие наблюдения своего адреса, независимо от порядка строк.
    def test_history(self):
        periods = [date(2025, 7, 1), date(2024, 10, 1), date(2025, 4, 1), date(2024, 10, 1)]
        fields  = {c: [0] * 4 for c in COUNTS + VOLUMES}
        fields["n_supply"] = [9, 2, 0, 0]
        fields["n_borrow"] = [0, 0, 1, 8]
        frame   = pl.DataFrame({"user": ["a", "a", "a", "b"], "quarter": periods, **fields})
        np.testing.assert_allclose(np.expm1(matrix(frame, HISTORY)),
                                   [[2, .5, 0, .5, 0], [0, 0, 0, 0, 0], [1, 1, 0, 0, 0], [0, 0, 0, 0, 0]])
        np.testing.assert_allclose(matrix(frame, HISTORY)[1:], matrix(frame.slice(1), HISTORY))
