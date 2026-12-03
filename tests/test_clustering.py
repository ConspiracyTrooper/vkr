"""Проверки временных границ и обработки нулей в модели типов Aave."""

import unittest
from datetime import date

import numpy as np
import polars as pl

from aave_sim.cluster_profiles import COUNTS, VOLUMES
from aave_sim.clustering import fit_probabilities, memberships, targets


class ClusterTest(unittest.TestCase):
    # При совпадении центров нечёткая модель делит вес только между точными совпадениями.
    def test_membership(self):
        squared = np.array([[0, 0, 4], [1, 2, 4]], dtype=float)
        np.testing.assert_allclose(memberships(squared, "fuzzy"), [[0.5, 0.5, 0], [4/7, 2/7, 1/7]])
        np.testing.assert_equal(memberships(squared, "hard"), [[1, 0, 0], [1, 0, 0]])

    # При известной смеси восстанавливаем вероятности без повторного сглаживания весами.
    def test_calibration(self):
        weights = np.array([[0.9, 0.1], [0.2, 0.8], [0.5, 0.5]])
        rates   = np.array([[0.1], [0.9]])
        np.testing.assert_allclose(fit_probabilities(weights, weights @ rates), rates, atol=1e-6)

    # Один адрес исчезает, другой действует без известной цены, третий пропускает квартал.
    def test_exact_next_quarter(self):
        quarters = [date(2024, 10, 1)] * 3 + [date(2025, 1, 1), date(2025, 4, 1)]
        fields   = {c: [0, 0, 0, 0, 0] for c in COUNTS + VOLUMES}
        fields["n_supply"]   = [0, 0, 0, 1, 1]
        fields["usd_supply"] = [0, 0, 0, None, 7]
        frame = pl.DataFrame({"user": ["a", "b", "c", "b", "c"], "quarter": quarters, **fields})
        effective, flags, usd = targets(frame)
        self.assertEqual(effective[0], np.datetime64("2025-01-01"))
        np.testing.assert_equal(flags[:3, 0], [False, True, False])
        np.testing.assert_equal(flags[:3, -1], [True, False, True])
        np.testing.assert_allclose(usd[:3, 0], [0, np.nan, 0], equal_nan=True)
