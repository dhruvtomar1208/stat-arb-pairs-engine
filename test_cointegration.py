import unittest
import numpy as np
import pandas as pd

from cointegration import (
    compute_ou_half_life,
    rank_top_pairs,
    scan_universe,
    test_pair_cointegration,
)


class TestCointegration(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(42)
        self.n = 600
        self.dates = pd.bdate_range("2024-01-01", periods=self.n)

    def _simulate_ou_spread(self, half_life: float, n: int, sigma: float = 1.0) -> pd.Series:
        """Simulate discrete AR(1) / OU process with exact theoretical half-life."""
        phi = 2.0 ** (-1.0 / half_life)
        z = np.zeros(n)
        for t in range(1, n):
            z[t] = phi * z[t - 1] + self.rng.normal(0.0, sigma)
        return pd.Series(z, index=pd.bdate_range("2024-01-01", periods=n))

    def test_synthetic_cointegrated_pair_detected(self) -> None:
        """Y = 10 + 2.0 * X + OU_noise must be detected as cointegrated with beta ~ 2.0."""
        x = pd.Series(100.0 + np.cumsum(self.rng.normal(0, 1.5, self.n)), index=self.dates)
        ou_noise = self._simulate_ou_spread(half_life=10.0, n=self.n, sigma=0.8)
        y = 10.0 + 2.0 * x + ou_noise

        res = test_pair_cointegration(y, x, alpha=0.05)
        self.assertTrue(res["is_cointegrated"])
        self.assertLess(res["p_value"], 0.01)
        self.assertAlmostEqual(res["hedge_ratio"], 2.0, delta=0.1)
        self.assertTrue(res["is_mean_reverting"])
        self.assertGreater(res["half_life_days"], 4.0)
        self.assertLess(res["half_life_days"], 25.0)

    def test_independent_random_walks_not_cointegrated(self) -> None:
        """Two independent random walks should not reject the no-cointegration null."""
        rng = np.random.default_rng(123)
        x = pd.Series(100.0 + np.cumsum(rng.normal(0, 1.0, self.n)), index=self.dates)
        y = pd.Series(200.0 + np.cumsum(rng.normal(0, 1.0, self.n)), index=self.dates)

        res = test_pair_cointegration(y, x, alpha=0.05)
        self.assertFalse(res["is_cointegrated"])
        self.assertGreater(res["p_value"], 0.05)

    def test_ou_half_life_accuracy(self) -> None:
        """OU estimator should accurately recover a 15-day theoretical half-life on a long sample."""
        spread = self._simulate_ou_spread(half_life=15.0, n=4000, sigma=1.0)
        ou = compute_ou_half_life(spread)
        self.assertTrue(ou["is_mean_reverting"])
        self.assertLess(ou["ou_lambda"], 0.0)
        self.assertAlmostEqual(ou["half_life_days"], 15.0, delta=3.0)

    def test_explosive_series_returns_infinite_half_life(self) -> None:
        """Diverging series (lambda >= 0) must return inf rather than a negative half-life."""
        t = np.arange(100, dtype=float)
        explosive = pd.Series(1.05 ** t)
        ou = compute_ou_half_life(explosive)
        self.assertFalse(ou["is_mean_reverting"])
        self.assertEqual(ou["half_life_days"], float("inf"))

    def test_scan_universe_count_and_ranking(self) -> None:
        """4 stocks must produce 6 unique pairs sorted by ascending p-value."""
        x = pd.Series(100.0 + np.cumsum(self.rng.normal(0, 1.0, self.n)), index=self.dates)
        y = 1.5 * x + self._simulate_ou_spread(half_life=8.0, n=self.n, sigma=0.5)
        z1 = pd.Series(50.0 + np.cumsum(self.rng.normal(0, 1.0, self.n)), index=self.dates)
        z2 = pd.Series(80.0 + np.cumsum(self.rng.normal(0, 1.0, self.n)), index=self.dates)

        prices = pd.DataFrame({"A": x, "B": y, "C": z1, "D": z2})
        sector_map = {"A": "Bank", "B": "Bank", "C": "IT", "D": "IT"}

        results = scan_universe(prices, sector_map=sector_map)
        self.assertEqual(len(results), 6)
        self.assertTrue(results["p_value"].is_monotonic_increasing)

        top, _ = rank_top_pairs(results, top_n=1)
        self.assertEqual({top.loc[0, "Stock_Y"], top.loc[0, "Stock_X"]}, {"A", "B"})


if __name__ == "__main__":
    unittest.main()