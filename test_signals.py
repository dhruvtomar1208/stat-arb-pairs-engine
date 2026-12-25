import unittest
import numpy as np
import pandas as pd

from signals import (
    build_position_state_machine,
    compute_rolling_spread_and_zscore,
    generate_pair_signals,
    verify_no_lookahead,
)


class TestSignals(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(42)

    def test_rolling_ols_recovers_exact_hedge_ratio(self) -> None:
        """Exact linear relation Y = 10 + 2.5*X should produce rolling beta = 2.5 after warmup."""
        n = 100
        dates = pd.bdate_range("2025-01-01", periods=n)
        x = pd.Series(100.0 + np.cumsum(self.rng.normal(0.0, 2.0, n)), index=dates)
        y = 10.0 + 2.5 * x

        df = compute_rolling_spread_and_zscore(y, x, beta_window=20, z_window=10)
        self.assertTrue(df["hedge_ratio"].iloc[:19].isna().all())
        np.testing.assert_allclose(df["hedge_ratio"].iloc[19:], 2.5, rtol=1e-10, atol=1e-10)

    def test_strict_shift1_entry_and_exit_timing(self) -> None:
        """Signal triggered at close t must ONLY become an active position on day t+1."""
        dates = pd.bdate_range("2025-01-01", periods=9)
        z = pd.Series([0.0, -1.0, -2.3, -1.5, -0.3, 0.2, 2.4, 0.4, 0.0], index=dates)

        pos_df = build_position_state_machine(z, entry_z=2.0, exit_z=0.5, stop_z=3.5)

        # Target positions decided at close t:
        # idx 2 (Z=-2.3): ENTER_LONG -> +1
        # idx 3 (Z=-1.5): HOLD       -> +1
        # idx 4 (Z=-0.3): EXIT_MEAN  ->  0
        # idx 6 (Z=+2.4): ENTER_SHORT-> -1
        # idx 7 (Z=+0.4): EXIT_MEAN  ->  0
        expected_target = [0, 0, 1, 1, 0, 0, -1, 0, 0]
        expected_exec = [0, 0, 0, 1, 1, 0, 0, -1, 0]  # Strictly shifted by 1 day

        self.assertEqual(pos_df["target_position"].tolist(), expected_target)
        self.assertEqual(pos_df["position"].tolist(), expected_exec)
        self.assertEqual(pos_df["signal_event"].iloc[2], "ENTER_LONG")
        self.assertEqual(pos_df["signal_event"].iloc[4], "EXIT_MEAN")
        self.assertEqual(pos_df["signal_event"].iloc[6], "ENTER_SHORT")

    def test_stop_loss_triggers_and_cooldown_prevents_whipsaw(self) -> None:
        """Stop-loss at |Z| > 3.5 must flatten and block re-entry until |Z| < exit_z."""
        dates = pd.bdate_range("2025-01-01", periods=8)
        z = pd.Series([0.0, -2.2, -3.8, -3.0, -2.5, -0.3, -2.4, 0.1], index=dates)

        pos_df = build_position_state_machine(z, entry_z=2.0, exit_z=0.5, stop_z=3.5)

        # idx 1: ENTER_LONG (+1)
        # idx 2: STOP_LOSS (0, cooldown starts)
        # idx 3 & 4: Z=-3.0, -2.5 stay FLAT during cooldown (no whipsaw!)
        # idx 5: Z=-0.3 resets cooldown
        # idx 6: Z=-2.4 re-enters cleanly (+1)
        # idx 7: Z=0.1 exits (0)
        expected_target = [0, 1, 0, 0, 0, 0, 1, 0]
        expected_exec = [0, 0, 1, 0, 0, 0, 0, 1]

        self.assertEqual(pos_df["target_position"].tolist(), expected_target)
        self.assertEqual(pos_df["position"].tolist(), expected_exec)
        self.assertEqual(pos_df["signal_event"].iloc[2], "STOP_LOSS")
        self.assertEqual(pos_df["signal_event"].iloc[3], "COOLDOWN")
        self.assertEqual(pos_df["signal_event"].iloc[5], "COOLDOWN_RESET")
        self.assertEqual(pos_df["signal_event"].iloc[6], "ENTER_LONG")

    def test_gap_past_stop_loss_does_not_open_position(self) -> None:
        """If Z jumps straight past stop_z while flat, do not open a doomed trade."""
        dates = pd.bdate_range("2025-01-01", periods=4)
        z = pd.Series([0.0, 4.1, -4.2, 0.0], index=dates)

        pos_df = build_position_state_machine(z, entry_z=2.0, exit_z=0.5, stop_z=3.5)
        self.assertEqual(pos_df["target_position"].tolist(), [0, 0, 0, 0])
        self.assertEqual(pos_df["position"].tolist(), [0, 0, 0, 0])

    def test_chan_truncation_zero_lookahead_bias(self) -> None:
        """Truncating the final 60 days must leave all earlier signals and positions identical."""
        n = 300
        dates = pd.bdate_range("2024-01-01", periods=n)
        x = pd.Series(500.0 + np.cumsum(self.rng.normal(0.0, 4.0, n)), index=dates)
        ou = np.zeros(n)
        for t in range(1, n):
            ou[t] = 0.92 * ou[t - 1] + self.rng.normal(0.0, 3.0)
        y = 1.8 * x + pd.Series(ou, index=dates)

        passed = verify_no_lookahead(
            y=y,
            x=x,
            cutoff_days=60,
            beta_window=60,
            z_window=20,
            entry_z=2.0,
            exit_z=0.5,
            stop_z=3.5,
        )
        self.assertTrue(passed)

    def test_invalid_thresholds_raise_value_error(self) -> None:
        """Invalid threshold ordering must fail fast."""
        dates = pd.bdate_range("2025-01-01", periods=100)
        s = pd.Series(np.linspace(100.0, 120.0, 100), index=dates)

        with self.assertRaises(ValueError):
            generate_pair_signals(s, s, entry_z=1.0, exit_z=1.5)
        with self.assertRaises(ValueError):
            generate_pair_signals(s, s, entry_z=2.0, exit_z=0.5, stop_z=1.8)


if __name__ == "__main__":
    unittest.main()