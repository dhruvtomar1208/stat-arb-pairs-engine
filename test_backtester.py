import unittest
import numpy as np
import pandas as pd

from backtester import compute_drawdown_stats, run_pair_backtest


class TestBacktester(unittest.TestCase):
    def test_exact_pnl_and_round_trip_costs_with_shift1(self) -> None:
        """1-day long spread trade must earn +5% gross and pay 10 bps entry + 10 bps exit."""
        dates = pd.bdate_range("2025-01-01", periods=5)
        sig_df = pd.DataFrame(
            {
                "price_y": [100.0, 100.0, 110.0, 110.0, 110.0],
                "price_x": [100.0, 100.0, 100.0, 100.0, 100.0],
                "hedge_ratio": [1.0, 1.0, 1.0, 1.0, 1.0],
                # Signal fires at Close 1 -> held during Day 2 -> exits at Close 2 (flat Day 3)
                "target_position": [0, 1, 0, 0, 0],
            },
            index=dates,
        )

        bt_df, trades_df, metrics = run_pair_backtest(
            sig_df, brokerage_bps=5.0, slippage_bps=5.0, initial_capital=100_000.0
        )

        # Position strictly shifted by 1 day
        self.assertEqual(bt_df["position"].tolist(), [0, 0, 1, 0, 0])

        # Day 2: w_y=+0.5, w_x=-0.5, ret_y=+10%, ret_x=0% => gross_return = +5.0%
        self.assertAlmostEqual(bt_df["gross_return"].iloc[2], 0.05, places=10)
        # Entry cost on Day 2 = 1.0 turnover * 10 bps = 0.0010
        self.assertAlmostEqual(bt_df["transaction_cost"].iloc[2], 0.001, places=10)
        # Exit cost on Day 3 = 1.0 turnover * 10 bps = 0.0010
        self.assertAlmostEqual(bt_df["transaction_cost"].iloc[3], 0.001, places=10)

        expected_final_eq = 100_000.0 * (1.0 + 0.049) * (1.0 - 0.001)
        self.assertAlmostEqual(bt_df["equity_net"].iloc[-1], expected_final_eq, places=6)

        # Trade log must reconcile exit cost & count 1 winning trade
        self.assertEqual(len(trades_df), 1)
        self.assertAlmostEqual(
            trades_df["net_return"].iloc[0], (1.0 + 0.049) * (1.0 - 0.001) - 1.0, places=10
        )
        self.assertEqual(metrics["num_trades"], 1)
        self.assertAlmostEqual(metrics["win_rate_pct"], 100.0, places=6)

    def test_no_lookahead_same_day_jump_not_captured(self) -> None:
        """A signal triggered on Day 1 close must NOT capture Day 1's price jump."""
        dates = pd.bdate_range("2025-01-01", periods=4)
        sig_df = pd.DataFrame(
            {
                "price_y": [100.0, 150.0, 150.0, 150.0],  # +50% jump happens on Day 1
                "price_x": [100.0, 100.0, 100.0, 100.0],
                "hedge_ratio": [1.0, 1.0, 1.0, 1.0],
                "target_position": [0, 1, 1, 0],          # Signal only arrives at Day 1 close
            },
            index=dates,
        )

        bt_df, _, _ = run_pair_backtest(sig_df, brokerage_bps=0.0, slippage_bps=0.0)
        # Day 1 position is 0, Day 2 & 3 prices are flat => total return must be 0.0
        self.assertAlmostEqual(bt_df["gross_return"].sum(), 0.0, places=12)
        self.assertAlmostEqual(bt_df["equity_net"].iloc[-1], bt_df["equity_net"].iloc[0], places=10)

    def test_drawdown_and_duration_math(self) -> None:
        """Verify exact peak-to-trough max drawdown (-25%) and underwater duration (3 days)."""
        eq = pd.Series([100.0, 120.0, 108.0, 90.0, 110.0, 125.0, 120.0])
        stats = compute_drawdown_stats(eq)
        # Peak 120 -> Trough 90 => -25%; underwater at indices 2, 3, 4 => duration = 3
        self.assertAlmostEqual(stats["max_drawdown"], -0.25, places=10)
        self.assertEqual(stats["max_dd_duration"], 3)

    def test_higher_transaction_costs_strictly_reduce_net_equity(self) -> None:
        """Increasing brokerage + slippage must monotonically reduce final net equity."""
        dates = pd.bdate_range("2025-01-01", periods=6)
        sig_df = pd.DataFrame(
            {
                "price_y": [100.0, 100.0, 104.0, 102.0, 105.0, 105.0],
                "price_x": [100.0, 100.0, 100.0, 101.0, 100.0, 100.0],
                "hedge_ratio": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                "target_position": [0, 1, 0, -1, 0, 0],
            },
            index=dates,
        )

        _, _, m0 = run_pair_backtest(sig_df, brokerage_bps=0.0, slippage_bps=0.0)
        _, _, m5 = run_pair_backtest(sig_df, brokerage_bps=5.0, slippage_bps=0.0)
        _, _, m10 = run_pair_backtest(sig_df, brokerage_bps=5.0, slippage_bps=5.0)

        self.assertGreater(m0["net_return_pct"], m5["net_return_pct"])
        self.assertGreater(m5["net_return_pct"], m10["net_return_pct"])
        self.assertEqual(m0["cost_drag_pct"], 0.0)
        self.assertGreater(m10["cost_drag_pct"], m5["cost_drag_pct"])

    def test_invalid_inputs_raise_value_error(self) -> None:
        """Missing columns or negative costs must fail fast."""
        df = pd.DataFrame({"price_y": [100.0, 101.0]})
        with self.assertRaises(ValueError):
            run_pair_backtest(df)

        good_df = pd.DataFrame(
            {
                "price_y": [100.0, 101.0],
                "price_x": [100.0, 101.0],
                "hedge_ratio": [1.0, 1.0],
                "target_position": [0, 0],
            }
        )
        with self.assertRaises(ValueError):
            run_pair_backtest(good_df, brokerage_bps=-1.0)


if __name__ == "__main__":
    unittest.main()