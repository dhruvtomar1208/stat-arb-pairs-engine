import unittest
import numpy as np
import pandas as pd

from arima_diagnostics import fit_ar1_model, run_ljung_box_test


class TestArimaDiagnostics(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(42)

    def _simulate_ar1(self, phi: float, n: int, mu: float = 5.0, sigma: float = 1.0) -> pd.Series:
        z = np.zeros(n)
        z[0] = mu
        for t in range(1, n):
            z[t] = mu + phi * (z[t - 1] - mu) + self.rng.normal(0.0, sigma)
        return pd.Series(z, index=pd.bdate_range("2015-01-01", periods=n))

    def test_ar1_recovers_phi_theta_and_half_life(self) -> None:
        """AR(1) MLE should recover phi_1, continuous theta, and exact half-life (12d)."""
        true_hl = 12.0
        true_phi = 2.0 ** (-1.0 / true_hl)
        spread = self._simulate_ar1(phi=true_phi, n=3000, mu=10.0, sigma=1.0)

        res = fit_ar1_model(spread)
        self.assertTrue(res["is_mean_reverting"])
        self.assertAlmostEqual(res["phi1"], true_phi, delta=0.02)
        self.assertAlmostEqual(res["theta_exact"], -np.log(true_phi), delta=0.02)
        self.assertAlmostEqual(res["half_life_ar1"], true_hl, delta=2.5)
        self.assertEqual(len(res["residuals"]), len(spread) - 1)

        lb = run_ljung_box_test(res["residuals"], lags=[5, 10, 20], alpha=0.01, model_df=1)
        self.assertTrue(bool(lb["is_white_noise"].all()))

    def test_ljung_box_passes_pure_white_noise(self) -> None:
        """Pure i.i.d. Gaussian noise must pass the Ljung-Box white-noise test."""
        noise = pd.Series(self.rng.normal(0.0, 1.0, size=1000))
        lb = run_ljung_box_test(noise, lags=[5, 10, 20], alpha=0.01, model_df=0)
        self.assertTrue(bool(lb["is_white_noise"].all()))
        self.assertTrue((lb["lb_pvalue"] > 0.05).all())

    def test_ljung_box_rejects_autocorrelated_series(self) -> None:
        """Strongly autocorrelated series must fail the Ljung-Box white-noise test."""
        autocorr = self._simulate_ar1(phi=0.7, n=500, mu=0.0, sigma=1.0)
        lb = run_ljung_box_test(autocorr, lags=[5, 10, 20], model_df=0)
        self.assertFalse(bool(lb["is_white_noise"].any()))
        self.assertTrue((lb["lb_pvalue"] < 0.01).all())

    def test_ar2_misspecification_caught_by_ljung_box(self) -> None:
        """Fitting AR(1) to a true AR(2) process must leave detectable autocorrelation."""
        n = 1200
        z = np.zeros(n)
        for t in range(2, n):
            z[t] = 0.30 * z[t - 1] + 0.45 * z[t - 2] + self.rng.normal(0.0, 1.0)
        ar2_series = pd.Series(z, index=pd.bdate_range("2020-01-01", periods=n))

        res = fit_ar1_model(ar2_series)
        lb = run_ljung_box_test(res["residuals"], lags=[5, 10, 20], model_df=1)
        self.assertLess(float(lb.loc[5, "lb_pvalue"]), 0.01)
        self.assertFalse(bool(lb.loc[5, "is_white_noise"]))

    def test_invalid_inputs_raise_value_error(self) -> None:
        """Short or constant series must fail fast."""
        with self.assertRaises(ValueError):
            fit_ar1_model(pd.Series([1.0, 2.0, 3.0]))
        with self.assertRaises(ValueError):
            fit_ar1_model(pd.Series([5.0] * 100))


if __name__ == "__main__":
    unittest.main()