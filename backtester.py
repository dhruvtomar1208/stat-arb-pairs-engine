import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Headless backend for clean PNG export
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from arima_diagnostics import load_candidate_pairs

DATA_DIR = Path("data")
PLOTS_DIR = Path("plots")
SUMMARY_PATH = DATA_DIR / "backtest_summary.csv"
EQUITY_PLOT_PATH = PLOTS_DIR / "backtest_equity_curves.png"

TRADING_DAYS = 252
DEFAULT_INITIAL_CAPITAL = 100_000.0  # INR per pair / portfolio baseline
DEFAULT_BROKERAGE_BPS = 5.0          # 5 bps/leg brokerage + statutory baseline
DEFAULT_SLIPPAGE_BPS = 5.0           # 5 bps/leg bid-ask + execution slippage


def compute_drawdown_stats(equity_curve: pd.Series) -> dict:
    """Compute drawdown series, maximum drawdown (%), and max drawdown duration (days)."""
    eq = pd.Series(equity_curve).dropna().astype(float)
    if eq.empty:
        return {
            "drawdown_series": pd.Series(dtype=float),
            "max_drawdown": 0.0,
            "max_dd_duration": 0,
        }

    high_watermark = eq.cummax()
    drawdown = eq / high_watermark - 1.0

    # Longest consecutive streak strictly below high watermark (Chan Ex. 3.5)
    underwater = drawdown < 0.0
    durations = np.zeros(len(eq), dtype=int)
    for i in range(len(eq)):
        if underwater.iloc[i]:
            durations[i] = (durations[i - 1] + 1) if i > 0 else 1
        else:
            durations[i] = 0

    return {
        "drawdown_series": drawdown,
        "max_drawdown": float(drawdown.min()),
        "max_dd_duration": int(durations.max()) if len(durations) else 0,
    }


def extract_trade_log(bt_df: pd.DataFrame, one_way_cost_rate: float) -> pd.DataFrame:
    """Group contiguous active position runs into individual round-trip trades.

    Includes both entry/rebalance costs during the trade AND the closing leg cost
    incurred when flattening back to 0 (or reversing direction).
    """
    pos = bt_df["position"].to_numpy(dtype=int)
    gross_ret = bt_df["gross_return"].to_numpy(dtype=float)
    net_ret = bt_df["net_return"].to_numpy(dtype=float)
    wy = bt_df["weight_y"].to_numpy(dtype=float)
    wx = bt_df["weight_x"].to_numpy(dtype=float)
    dates = bt_df.index

    trades: list[dict] = []
    n = len(pos)
    i = 0

    while i < n:
        if pos[i] == 0:
            i += 1
            continue

        direction = pos[i]
        start = i
        while i + 1 < n and pos[i + 1] == direction:
            i += 1
        end = i

        # Compound daily returns while holding [start .. end]
        trade_gross = float(np.prod(1.0 + gross_ret[start : end + 1]) - 1.0)
        trade_net = float(np.prod(1.0 + net_ret[start : end + 1]) - 1.0)

        # Attribute closing cost incurred on bar end + 1 if trade closed within sample
        closed = (end + 1) < n
        if closed:
            exit_notional = abs(wy[end]) + abs(wx[end])
            exit_cost = exit_notional * one_way_cost_rate
            trade_net = (1.0 + trade_net) * (1.0 - exit_cost) - 1.0

        trades.append(
            {
                "entry_date": dates[start],
                "exit_date": dates[end + 1] if closed else dates[end],
                "direction": "LONG_SPREAD" if direction > 0 else "SHORT_SPREAD",
                "holding_days": int(end - start + 1),
                "closed": closed,
                "gross_return": trade_gross,
                "net_return": trade_net,
            }
        )
        i += 1

    return pd.DataFrame(trades)


def compute_performance_metrics(
    bt_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    label: str = "Strategy",
) -> dict:
    """Compute CAGR, Annualized Sharpe, Max Drawdown, Win Rate, and cost drag."""
    net_ret = bt_df["net_return"].astype(float)
    gross_ret = bt_df["gross_return"].astype(float)
    eq_net = bt_df["equity_net"].astype(float)
    eq_gross = bt_df["equity_gross"].astype(float)

    n_days = len(net_ret)
    years = n_days / TRADING_DAYS if n_days > 0 else 0.0

    total_ret_gross = float(eq_gross.iloc[-1] / eq_gross.iloc[0] - 1.0) if n_days > 0 else 0.0
    total_ret_net = float(eq_net.iloc[-1] / eq_net.iloc[0] - 1.0) if n_days > 0 else 0.0

    if years > 0.0 and eq_net.iloc[-1] > 0.0:
        cagr_net = float((eq_net.iloc[-1] / eq_net.iloc[0]) ** (1.0 / years) - 1.0)
        cagr_gross = float((eq_gross.iloc[-1] / eq_gross.iloc[0]) ** (1.0 / years) - 1.0)
    else:
        cagr_net = -1.0
        cagr_gross = -1.0

    # Self-financing market-neutral Sharpe (no risk-free rate deduction; Chan Ch. 3)
    net_std = float(net_ret.std(ddof=1)) if n_days > 1 else 0.0
    gross_std = float(gross_ret.std(ddof=1)) if n_days > 1 else 0.0
    sharpe_net = float(np.sqrt(TRADING_DAYS) * net_ret.mean() / net_std) if net_std > 1e-12 else 0.0
    sharpe_gross = float(np.sqrt(TRADING_DAYS) * gross_ret.mean() / gross_std) if gross_std > 1e-12 else 0.0
    ann_vol_net = float(net_std * np.sqrt(TRADING_DAYS))

    dd_stats = compute_drawdown_stats(eq_net)

    # Trade-level win rate & profit factor
    num_trades = int(len(trades_df))
    if num_trades > 0:
        wins = trades_df[trades_df["net_return"] > 0.0]["net_return"]
        losses = trades_df[trades_df["net_return"] < 0.0]["net_return"]
        win_rate = float(len(wins) / num_trades)
        gross_profit = float(wins.sum())
        gross_loss = float(abs(losses.sum()))
        profit_factor = (
            float(gross_profit / gross_loss)
            if gross_loss > 1e-12
            else (float("inf") if gross_profit > 0 else 0.0)
        )
        avg_trade_ret = float(trades_df["net_return"].mean())
        avg_hold_days = float(trades_df["holding_days"].mean())
    else:
        win_rate = 0.0
        profit_factor = 0.0
        avg_trade_ret = 0.0
        avg_hold_days = 0.0

    return {
        "Pair": label,
        "trading_days": int(n_days),
        "num_trades": num_trades,
        "win_rate_pct": win_rate * 100.0,
        "profit_factor": profit_factor,
        "avg_trade_ret_pct": avg_trade_ret * 100.0,
        "avg_hold_days": avg_hold_days,
        "gross_return_pct": total_ret_gross * 100.0,
        "net_return_pct": total_ret_net * 100.0,
        "cost_drag_pct": (total_ret_gross - total_ret_net) * 100.0,
        "cagr_gross_pct": cagr_gross * 100.0,
        "cagr_net_pct": cagr_net * 100.0,
        "ann_vol_pct": ann_vol_net * 100.0,
        "sharpe_gross": sharpe_gross,
        "sharpe_net": sharpe_net,
        "max_dd_pct": dd_stats["max_drawdown"] * 100.0,
        "max_dd_days": dd_stats["max_dd_duration"],
    }


def run_pair_backtest(
    signals_df: pd.DataFrame,
    brokerage_bps: float = DEFAULT_BROKERAGE_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    signal_col: str = "target_position",
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run a strictly causal vectorized pairs backtest applying signals.shift(1).

    Expects `signals_df` with columns:
      - price_y, price_x: daily adjusted close prices
      - hedge_ratio: close-t hedge ratio beta_t (shifted by 1 inside this function)
      - target_position (or `signal_col`): close-t target position in {-1, 0, +1}
    """
    required = {"price_y", "price_x", "hedge_ratio", signal_col}
    missing = required.difference(signals_df.columns)
    if missing:
        raise ValueError(f"signals_df missing required columns: {sorted(missing)}")
    if brokerage_bps < 0.0 or slippage_bps < 0.0:
        raise ValueError("brokerage_bps and slippage_bps must be non-negative.")
    if initial_capital <= 0.0:
        raise ValueError("initial_capital must be strictly positive.")

    df = signals_df.sort_index().copy()
    py = df["price_y"].astype(float)
    px = df["price_x"].astype(float)

    # 1. Strict shift(1): decisions & prices known at close t-1 govern day t exposure
    held_pos = df[signal_col].shift(1).fillna(0.0).astype(int)
    held_beta = df["hedge_ratio"].shift(1).astype(float)
    prev_py = py.shift(1)
    prev_px = px.shift(1)

    # Guard against NaN beta on warmup bars
    valid_beta = held_beta.notna() & prev_py.notna() & prev_px.notna()
    held_pos = held_pos.where(valid_beta, 0)

    # 2. Gross-notional normalized weights (|w_y| + |w_x| = 1.0 when active, 0 when flat)
    gross_notional = prev_py + held_beta.abs() * prev_px
    safe_notional = gross_notional.where(gross_notional > 1e-12)

    weight_y = (held_pos * prev_py / safe_notional).fillna(0.0)
    weight_x = (-held_pos * held_beta * prev_px / safe_notional).fillna(0.0)

    # 3. Vectorized daily asset returns & gross strategy return
    ret_y = py.pct_change().fillna(0.0)
    ret_x = px.pct_change().fillna(0.0)
    gross_return = weight_y * ret_y + weight_x * ret_x

    # 4. Vectorized one-way turnover & transaction costs (brokerage + slippage per leg)
    one_way_cost_rate = (brokerage_bps + slippage_bps) / 10_000.0
    turnover_y = weight_y.diff().abs().fillna(weight_y.abs())
    turnover_x = weight_x.diff().abs().fillna(weight_x.abs())
    turnover = turnover_y + turnover_x
    transaction_cost = turnover * one_way_cost_rate

    net_return = gross_return - transaction_cost

    # 5. Compounded equity & drawdown curves
    equity_gross = initial_capital * (1.0 + gross_return).cumprod()
    equity_net = initial_capital * (1.0 + net_return).cumprod()
    dd_stats = compute_drawdown_stats(equity_net)

    bt_df = pd.DataFrame(
        {
            "price_y": py,
            "price_x": px,
            "target_position": df[signal_col].astype(int),
            "position": held_pos.astype(int),
            "exec_hedge_ratio": held_beta,
            "weight_y": weight_y,
            "weight_x": weight_x,
            "ret_y": ret_y,
            "ret_x": ret_x,
            "gross_return": gross_return,
            "turnover": turnover,
            "transaction_cost": transaction_cost,
            "net_return": net_return,
            "equity_gross": equity_gross,
            "equity_net": equity_net,
            "drawdown": dd_stats["drawdown_series"],
        },
        index=df.index,
    )

    trades_df = extract_trade_log(bt_df, one_way_cost_rate=one_way_cost_rate)
    metrics = compute_performance_metrics(bt_df, trades_df)
    return bt_df, trades_df, metrics


def build_equal_weight_portfolio(
    pair_backtests: dict[str, pd.DataFrame],
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
) -> tuple[pd.DataFrame, dict]:
    """Combine multiple pair backtests into an equal-weight portfolio."""
    if not pair_backtests:
        raise ValueError("pair_backtests cannot be empty.")

    gross_panel = pd.concat(
        {name: df["gross_return"] for name, df in pair_backtests.items()}, axis=1
    ).fillna(0.0)
    net_panel = pd.concat(
        {name: df["net_return"] for name, df in pair_backtests.items()}, axis=1
    ).fillna(0.0)
    cost_panel = pd.concat(
        {name: df["transaction_cost"] for name, df in pair_backtests.items()}, axis=1
    ).fillna(0.0)

    port_gross = gross_panel.mean(axis=1)
    port_net = net_panel.mean(axis=1)
    port_cost = cost_panel.mean(axis=1)

    eq_gross = initial_capital * (1.0 + port_gross).cumprod()
    eq_net = initial_capital * (1.0 + port_net).cumprod()
    dd_stats = compute_drawdown_stats(eq_net)

    port_df = pd.DataFrame(
        {
            "gross_return": port_gross,
            "transaction_cost": port_cost,
            "net_return": port_net,
            "equity_gross": eq_gross,
            "equity_net": eq_net,
            "drawdown": dd_stats["drawdown_series"],
        },
        index=net_panel.index,
    )

    # Aggregate trade stats cleanly across component pairs handled by caller; pass empty here
    metrics = compute_performance_metrics(port_df, pd.DataFrame(), label="EQUAL_WEIGHT_PORTFOLIO")
    return port_df, metrics


def plot_equity_curves(
    pair_backtests: dict[str, pd.DataFrame],
    pair_metrics: dict[str, dict],
    portfolio_df: pd.DataFrame,
    portfolio_metrics: dict,
    total_cost_bps: float,
    save_path: Path,
) -> None:
    """Save 2-panel equity curve & underwater drawdown tearsheet plot."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )

    # Panel 1: Equity curves (rebased to 100 for easy comparison)
    for label, bt_df in pair_backtests.items():
        m = pair_metrics[label]
        rebased = 100.0 * bt_df["equity_net"] / bt_df["equity_net"].iloc[0]
        ax1.plot(
            rebased.index,
            rebased,
            linewidth=1.3,
            alpha=0.85,
            label=f"{label} (Sharpe={m['sharpe_net']:.2f}, CAGR={m['cagr_net_pct']:.1f}%)",
        )

    port_gross_rebased = 100.0 * portfolio_df["equity_gross"] / portfolio_df["equity_gross"].iloc[0]
    port_net_rebased = 100.0 * portfolio_df["equity_net"] / portfolio_df["equity_net"].iloc[0]

    ax1.plot(
        port_gross_rebased.index,
        port_gross_rebased,
        color="gray",
        linestyle="--",
        linewidth=1.3,
        label=f"Portfolio Gross (Sharpe={portfolio_metrics['sharpe_gross']:.2f})",
    )
    ax1.plot(
        port_net_rebased.index,
        port_net_rebased,
        color="black",
        linewidth=2.2,
        label=(
            f"Portfolio Net (Sharpe={portfolio_metrics['sharpe_net']:.2f}, "
            f"CAGR={portfolio_metrics['cagr_net_pct']:.1f}%, "
            f"MaxDD={portfolio_metrics['max_dd_pct']:.1f}%)"
        ),
    )
    ax1.axhline(100.0, color="black", linestyle=":", linewidth=0.8, alpha=0.5)
    ax1.set_title(
        f"NSE Pairs Backtest — Equity Curves (Base = 100 | Cost = {total_cost_bps:.1f} bps/leg)",
        fontsize=12,
        fontweight="bold",
    )
    ax1.set_ylabel("Indexed Equity (Base = 100)")
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.grid(True, alpha=0.3)

    # Panel 2: Underwater drawdown curve for the equal-weight portfolio
    dd_pct = portfolio_df["drawdown"] * 100.0
    ax2.fill_between(dd_pct.index, dd_pct, 0.0, color="#d62728", alpha=0.30, label="Portfolio Net Drawdown (%)")
    ax2.plot(dd_pct.index, dd_pct, color="#d62728", linewidth=1.1)
    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_title(
        f"Portfolio Underwater Drawdown | Max DD = {portfolio_metrics['max_dd_pct']:.2f}% | "
        f"Max Duration = {portfolio_metrics['max_dd_days']} trading days",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.legend(loc="lower left", fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vectorized pairs-trading backtester with shift(1) and brokerage/slippage model."
    )
    parser.add_argument(
        "--brokerage-bps",
        type=float,
        default=DEFAULT_BROKERAGE_BPS,
        help="Brokerage + statutory fees in bps per leg (default = 5.0).",
    )
    parser.add_argument(
        "--slippage-bps",
        type=float,
        default=DEFAULT_SLIPPAGE_BPS,
        help="Bid-ask + execution slippage in bps per leg (default = 5.0).",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=DEFAULT_INITIAL_CAPITAL,
        help="Initial capital in INR (default = 100000).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    total_bps = args.brokerage_bps + args.slippage_bps
    pairs = load_candidate_pairs()

    print(
        f"\nRunning vectorized backtest | Initial Capital = INR {args.capital:,.0f} | "
        f"Brokerage = {args.brokerage_bps:.1f} bps/leg + Slippage = {args.slippage_bps:.1f} bps/leg "
        f"(Total = {total_bps:.1f} bps/leg)"
    )

    pair_backtests: dict[str, pd.DataFrame] = {}
    pair_metrics: dict[str, dict] = {}
    all_trades: list[pd.DataFrame] = []
    summary_rows: list[dict] = []

    for stock_y, stock_x in pairs:
        y_clean = stock_y.replace(".NS", "")
        x_clean = stock_x.replace(".NS", "")
        sig_path = DATA_DIR / f"signals_{y_clean}_{x_clean}.csv"
        if not sig_path.exists():
            raise FileNotFoundError(
                f"{sig_path} not found. Run `python signals.py` first."
            )

        sig_df = pd.read_csv(sig_path, index_col="Date", parse_dates=True).sort_index()
        label = f"{y_clean}/{x_clean}"

        bt_df, trades_df, metrics = run_pair_backtest(
            signals_df=sig_df,
            brokerage_bps=args.brokerage_bps,
            slippage_bps=args.slippage_bps,
            initial_capital=args.capital,
        )
        metrics["Pair"] = label

        bt_out_path = DATA_DIR / f"backtest_{y_clean}_{x_clean}.csv"
        bt_df.to_csv(bt_out_path)

        pair_backtests[label] = bt_df
        pair_metrics[label] = metrics
        summary_rows.append(metrics)
        if not trades_df.empty:
            trades_df = trades_df.copy()
            trades_df.insert(0, "Pair", label)
            all_trades.append(trades_df)

    # Equal-weight multi-pair portfolio
    port_df, port_metrics = build_equal_weight_portfolio(
        pair_backtests=pair_backtests, initial_capital=args.capital
    )
    if all_trades:
        combined_trades = pd.concat(all_trades, ignore_index=True)
        port_trade_stats = compute_performance_metrics(
            port_df, combined_trades, label="EQUAL_WEIGHT_PORTFOLIO"
        )
        port_metrics = port_trade_stats
    summary_rows.append(port_metrics)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_PATH, index=False)

    display_cols = [
        "Pair",
        "num_trades",
        "win_rate_pct",
        "gross_return_pct",
        "net_return_pct",
        "cost_drag_pct",
        "cagr_net_pct",
        "sharpe_gross",
        "sharpe_net",
        "max_dd_pct",
        "max_dd_days",
    ]
    print("\n=== Backtest Performance Tearsheet ===")
    print(
        summary_df[display_cols].to_string(
            index=False,
            float_format=lambda v: f"{v:.2f}",
        )
    )

    # Quick transaction-cost sensitivity check on Equal-Weight Portfolio (0 vs 5 vs 10 bps/leg)
    print("\n=== Transaction-Cost Sensitivity (Equal-Weight Portfolio) ===")
    sens_rows: list[dict] = []
    for bps in [0.0, 5.0, 10.0, 15.0]:
        temp_bts: dict[str, pd.DataFrame] = {}
        for stock_y, stock_x in pairs:
            y_clean, x_clean = stock_y.replace(".NS", ""), stock_x.replace(".NS", "")
            sig_df = pd.read_csv(
                DATA_DIR / f"signals_{y_clean}_{x_clean}.csv",
                index_col="Date",
                parse_dates=True,
            ).sort_index()
            bt_tmp, _, _ = run_pair_backtest(
                sig_df, brokerage_bps=bps, slippage_bps=0.0, initial_capital=args.capital
            )
            temp_bts[f"{y_clean}/{x_clean}"] = bt_tmp
        _, pm = build_equal_weight_portfolio(temp_bts, initial_capital=args.capital)
        sens_rows.append(
            {
                "cost_bps_per_leg": bps,
                "round_trip_bps": 2.0 * bps,
                "net_return_pct": pm["net_return_pct"],
                "cagr_net_pct": pm["cagr_net_pct"],
                "sharpe_net": pm["sharpe_net"],
                "max_dd_pct": pm["max_dd_pct"],
            }
        )
    print(
        pd.DataFrame(sens_rows).to_string(
            index=False,
            float_format=lambda v: f"{v:.2f}",
        )
    )

    plot_equity_curves(
        pair_backtests=pair_backtests,
        pair_metrics=pair_metrics,
        portfolio_df=port_df,
        portfolio_metrics=port_metrics,
        total_cost_bps=total_bps,
        save_path=EQUITY_PLOT_PATH,
    )

    print("\nSaved outputs:")
    print(f"  - Summary CSV : {SUMMARY_PATH}")
    print(f"  - Equity Plot : {EQUITY_PLOT_PATH}")


if __name__ == "__main__":
    main()