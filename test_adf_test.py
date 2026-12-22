import unittest
import numpy as np
import pandas as pd

from adf_test import compute_log_returns, compute_ols_spread, run_adf_test


class TestADFModule(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(42)

    def test_stationary_white_noise(self) -> None:
        """Pure i.i.d. Gaussian noise must be classified as Stationary."""
        noise = pd.Series(self.rng.normal(0.0, 1.0, size=500))
        res = run_adf_test(noise)
        self.assertTrue(res["is_stationary"])
        self.assertEqual(res["verdict"], "Stationary")
        self.assertLess(res["p_value"], 0.05)
        self.assertLess(res["adf_stat"], res["crit_5pct"])

    def test_nonstationary_random_walk(self) -> None:
        """A random walk with drift must be classified as Non-Stationary."""
        rw = pd.Series(100.0 + np.cumsum(self.rng.normal(0.05, 1.0, size=600)))
        res = run_adf_test(rw)
        self.assertFalse(res["is_stationary"])
        self.assertEqual(res["verdict"], "Non-Stationary")
        self.assertGreaterEqual(res["p_value"], 0.05)

    def test_log_returns_make_price_series_stationary(self) -> None:
        """Raw geometric random walk is non-stationary, but its log returns are stationary."""
        daily_shocks = self.rng.normal(0.0005, 0.015, size=500)
        prices = pd.DataFrame({"STOCK": 100.0 * np.exp(np.cumsum(daily_shocks))})
        log_ret = compute_log_returns(prices)["STOCK"]

        self.assertFalse(run_adf_test(prices["STOCK"])["is_stationary"])
        self.assertTrue(run_adf_test(log_ret)["is_stationary"])

    def test_ols_spread_on_synthetic_cointegrated_pair(self) -> None:
        """Two non-stationary series with a fixed linear link must yield a stationary OLS spread."""
        x = pd.Series(100.0 + np.cumsum(self.rng.normal(0.05, 1.0, size=600)))
        y = 20.0 + 1.5 * x + self.rng.normal(0.0, 0.5, size=600)

        spread, beta, _ = compute_ols_spread(y, x)

        self.assertAlmostEqual(beta, 1.5, delta=0.05)
        self.assertFalse(run_adf_test(x)["is_stationary"])
        self.assertFalse(run_adf_test(y)["is_stationary"])
        self.assertTrue(run_adf_test(spread)["is_stationary"])

    def test_invalid_inputs_raise_value_error(self) -> None:
        """Constant or too-short series should fail fast with ValueError."""
        with self.assertRaises(ValueError):
            run_adf_test(pd.Series([100.0] * 100))
        with self.assertRaises(ValueError):
            run_adf_test(pd.Series([1.0, 2.0, 3.0]))


if __name__ == "__main__":
    unittest.main()