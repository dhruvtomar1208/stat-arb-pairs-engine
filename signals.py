import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Headless backend for clean PNG export
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from arima_diagnostics import load_candidate_pairs
from cointegration import DATA_PATH, DEFAULT_LOOKBACK_DAYS, load_or_fetch_prices

SIGNALS_DIR = Path("data")
SUMMARY_PATH = SIGNALS_DIR / "signals_summary.csv"
PLOTS_DIR = Path("plots")

DEFAULT_BETA_WINDOW = 60
DEFAULT_Z_WINDOW = 20
DEFAULT_ENTRY_Z = 2.0
DEFAULT_EXIT_Z = 0.5
DEFAULT_STOP_Z = 3.5


def validate_parameters(
    beta_window: int,
    z_window: int,
    entry_z: float,
    exit_z: float,
    stop_z: float | None,
) -> None:
    """Fail fast on invalid rolling windows or threshold ordering."""
    if beta_window < 5:
        raise ValueError(f"beta_window must be >= 5; got {beta_window}.")
    if z_window < 5:
        raise ValueError(f"z_window must be >= 5; got {z_window}.")
    if not (0.0 <= exit_z < entry_z):
        raise ValueError(
            f"Thresholds must satisfy 0 <= exit_z < entry_z; got exit_z={exit_z}, entry_z={entry_z}."
        )
    if stop_z is not None and stop_z <= entry_z:
        raise ValueError(
            f"stop_z must be strictly greater than entry_z; got stop_z={stop_z}, entry_z={entry_z}."
        )


def compute_rolling_spread_and_zscore(
    y: pd.Series,
    x: pd.Series,
    beta_window: int = DEFAULT_BETA_WINDOW,
    z_window: int = DEFAULT_Z_WINDOW,
) -> pd.DataFrame:
    """Compute strictly causal rolling OLS hedge ratio, spread, and rolling Z-score.

    All rolling moments at index t use only prices up to and including close t.
    """
    aligned = pd.concat([y.rename("price_y"), x.rename("price_x")], axis=1).dropna()
    min_required = max(beta_window, z_window) + 2
    if len(aligned) < min_required:
        raise ValueError(
            f"Need at least {min_required} aligned rows; got {len(aligned)}."
        )

    py = aligned["price_y"].astype(float)
    px = aligned["price_x"].astype(float)

    # 1. Trailing rolling OLS slope: Cov(Y, X) / Var(X) over beta_window
    var_x_beta = px.rolling(window=beta_window, min_periods=beta_window).var(ddof=1)
    cov_yx_beta = py.rolling(window=beta_window, min_periods=beta_window).cov(px)
    hedge_ratio = cov_yx_beta / var_x_beta.where(var_x_beta > 1e-12)

    # 2. Spread & exact trailing z_window moments for the current hedge ratio beta_t
    spread = py - hedge_ratio * px

    mean_y_z = py.rolling(window=z_window, min_periods=z_window).mean()
    mean_x_z = px.rolling(window=z_window, min_periods=z_window).mean()
    var_y_z = py.rolling(window=z_window, min_periods=z_window).var(ddof=1)
    var_x_z = px.rolling(window=z_window, min_periods=z_window).var(ddof=1)
    cov_yx_z = py.rolling(window=z_window, min_periods=z_window).cov(px)

    rolling_mean = mean_y_z - hedge_ratio * mean_x_z
    rolling_var = var_y_z + (hedge_ratio ** 2) * var_x_z - 2.0 * hedge_ratio * cov_yx_z
    rolling_std = np.sqrt(np.maximum(rolling_var, 0.0))

    zscore = (spread - rolling_mean) / rolling_std.where(rolling_std > 1e-12)

    return pd.DataFrame(
        {
            "price_y": py,
            "price_x": px,
            "hedge_ratio": hedge_ratio,
            "spread": spread,
            "rolling_mean": rolling_mean,
            "rolling_std": rolling_std,
            "zscore": zscore,
        },
        index=aligned.index,
    )


def build_position_state_machine(
    zscore: pd.Series,
    hedge_ratio: pd.Series | None = None,
    entry_z: float = DEFAULT_ENTRY_Z,
    exit_z: float = DEFAULT_EXIT_Z,
    stop_z: float | None = DEFAULT_STOP_Z,
    require_positive_beta: bool = True,
) -> pd.DataFrame:
    """Convert a Z-score series into target positions (close t) and executable positions (shift(1)).

    State rules evaluated at close t:
      - Flat (0):
          * If cooling down after a stop-loss, stay flat until |Z_t| < exit_z.
          * Enter Long Spread (+1) if Z_t < -entry_z (and |Z_t| <= stop_z if stop_z set).
          * Enter Short Spread (-1) if Z_t > +entry_z (and |Z_t| <= stop_z if stop_z set).
      - Active (+1 or -1):
          * Stop-loss to Flat (0) if |Z_t| > stop_z (activates cooldown).
          * Profit exit to Flat (0) if |Z_t| < exit_z.
          * Otherwise hold current position.
    """
    n = len(zscore)
    z_vals = zscore.to_numpy(dtype=float)
    beta_vals = (
        hedge_ratio.to_numpy(dtype=float)
        if hedge_ratio is not None
        else np.ones(n, dtype=float)
    )

    target_pos = np.zeros(n, dtype=int)
    events = np.full(n, "HOLD", dtype=object)

    current_pos = 0
    stopped_out = False

    for i in range(n):
        z = z_vals[i]
        beta = beta_vals[i]

        if not np.isfinite(z) or not np.isfinite(beta):
            target_pos[i] = 0
            events[i] = "WARMUP"
            current_pos = 0
            continue

        abs_z = abs(z)
        beta_ok = (not require_positive_beta) or (beta > 0.0)

        if current_pos == 0:
            if stopped_out:
                if abs_z < exit_z:
                    stopped_out = False
                    events[i] = "COOLDOWN_RESET"
                else:
                    events[i] = "COOLDOWN"
            else:
                within_stop = (stop_z is None) or (abs_z <= stop_z)
                if beta_ok and within_stop and z < -entry_z:
                    current_pos = 1
                    events[i] = "ENTER_LONG"
                elif beta_ok and within_stop and z > entry_z:
                    current_pos = -1
                    events[i] = "ENTER_SHORT"
                else:
                    events[i] = "FLAT"
        else:
            if stop_z is not None and abs_z > stop_z:
                current_pos = 0
                stopped_out = True
                events[i] = "STOP_LOSS"
            elif abs_z < exit_z:
                current_pos = 0
                events[i] = "EXIT_MEAN"
            elif not beta_ok:
                current_pos = 0
                events[i] = "EXIT_NEG_BETA"
            else:
                events[i] = "HOLD"

        target_pos[i] = current_pos

    target_series = pd.Series(target_pos, index=zscore.index, name="target_position")

    # Strict shift(1): decision made at close t-1 is executed/held during day t
    exec_position = target_series.shift(1).fillna(0).astype(int)
    exec_position.name = "position"

    return pd.DataFrame(
        {
            "signal_event": pd.Series(events, index=zscore.index),
            "target_position": target_series,
            "position": exec_position,
        },
        index=zscore.index,
    )


def generate_pair_signals(
    y: pd.Series,
    x: pd.Series,
    beta_window: int = DEFAULT_BETA_WINDOW,
    z_window: int = DEFAULT_Z_WINDOW,
    entry_z: float = DEFAULT_ENTRY_Z,
    exit_z: float = DEFAULT_EXIT_Z,
    stop_z: float | None = DEFAULT_STOP_Z,
    require_positive_beta: bool = True,
) -> pd.DataFrame:
    """Full causal signal pipeline: rolling spread -> rolling Z-score -> shifted positions."""
    validate_parameters(beta_window, z_window, entry_z, exit_z, stop_z)

    spread_df = compute_rolling_spread_and_zscore(
        y=y, x=x, beta_window=beta_window, z_window=z_window
    )
    pos_df = build_position_state_machine(
        zscore=spread_df["zscore"],
        hedge_ratio=spread_df["hedge_ratio"],
        entry_z=entry_z,
        exit_z=exit_z,
        stop_z=stop_z,
        require_positive_beta=require_positive_beta,
    )

    out = pd.concat([spread_df, pos_df], axis=1)

    # Shifted executable hedge ratio & leg shares (strictly known at close t-1)
    out["exec_hedge_ratio"] = out["hedge_ratio"].shift(1)
    out["leg_y_units"] = out["position"].astype(float)
    out["leg_x_units"] = (-out["position"].astype(float) * out["exec_hedge_ratio"]).fillna(0.0)
    out["trade_turnover"] = out["position"].diff().abs().fillna(out["position"].abs())
    return out


def verify_no_lookahead(
    y: pd.Series,
    x: pd.Series,
    cutoff_days: int = 60,
    **kwargs,
) -> bool:
    """Ernest Chan Ch. 3 truncation test: cutting off the last N days must not alter past signals."""
    full_df = generate_pair_signals(y, x, **kwargs)
    trunc_df = generate_pair_signals(y.iloc[:-cutoff_days], x.iloc[:-cutoff_days], **kwargs)

    cols = ["hedge_ratio", "zscore", "target_position", "position", "exec_hedge_ratio"]
    left = full_df[cols].iloc[:-cutoff_days]
    right = trunc_df[cols]

    try:
        pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=1e-12, atol=1e-12)
        return True
    except AssertionError:
        return False


def summarize_signals(signals_df: pd.DataFrame, stock_y: str, stock_x: str) -> dict:
    """Compute trade frequency, exit breakdown, and holding-period stats."""
    events = signals_df["signal_event"]
    pos = signals_df["position"]
    valid_days = int(signals_df["zscore"].notna().sum())

    long_entries = int((events == "ENTER_LONG").sum())
    short_entries = int((events == "ENTER_SHORT").sum())
    total_entries = long_entries + short_entries
    mean_exits = int((events == "EXIT_MEAN").sum())
    stop_losses = int((events == "STOP_LOSS").sum())
    days_in_market = int((pos != 0).sum())

    pct_in_market = (100.0 * days_in_market / valid_days) if valid_days > 0 else 0.0
    avg_hold_days = (days_in_market / total_entries) if total_entries > 0 else 0.0

    return {
        "Stock_Y": stock_y,
        "Stock_X": stock_x,
        "valid_days": valid_days,
        "long_entries": long_entries,
        "short_entries": short_entries,
        "total_entries": total_entries,
        "mean_exits": mean_exits,
        "stop_losses": stop_losses,
        "days_in_market": days_in_market,
        "pct_in_market": pct_in_market,
        "avg_hold_days": avg_hold_days,
        "latest_beta": float(signals_df["hedge_ratio"].iloc[-1]),
        "latest_zscore": float(signals_df["zscore"].iloc[-1]),
        "latest_position": int(signals_df["position"].iloc[-1]),
    }


def plot_pair_signals(
    signals_df: pd.DataFrame,
    stock_y: str,
    stock_x: str,
    entry_z: float,
    exit_z: float,
    stop_z: float | None,
    beta_window: int,
    z_window: int,
    save_path: Path,
) -> None:
    """Save a 2-panel chart: Rolling Z-score with trade markers + Shifted Position & Beta."""
    df = signals_df.dropna(subset=["zscore"])
    if df.empty:
        return

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )

    # Panel 1: Rolling Z-score + Thresholds + Event Markers
    ax1.plot(df.index, df["zscore"], color="#1f77b4", linewidth=1.2, label="Rolling Z-Score")
    ax1.axhline(0.0, color="black", linestyle="-", linewidth=0.8, alpha=0.6)
    ax1.axhline(entry_z, color="#d62728", linestyle="--", linewidth=1.0, label=f"Entry (+/-{entry_z:.1f})")
    ax1.axhline(-entry_z, color="#d62728", linestyle="--", linewidth=1.0)
    ax1.axhspan(-exit_z, exit_z, color="#2ca02c", alpha=0.12, label=f"Exit Band (+/-{exit_z:.1f})")

    if stop_z is not None:
        ax1.axhline(stop_z, color="#7f0000", linestyle=":", linewidth=1.1, label=f"Stop-Loss (+/-{stop_z:.1f})")
        ax1.axhline(-stop_z, color="#7f0000", linestyle=":", linewidth=1.1)

    long_pts = df[df["signal_event"] == "ENTER_LONG"]
    short_pts = df[df["signal_event"] == "ENTER_SHORT"]
    exit_pts = df[df["signal_event"] == "EXIT_MEAN"]
    stop_pts = df[df["signal_event"] == "STOP_LOSS"]

    if not long_pts.empty:
        ax1.scatter(long_pts.index, long_pts["zscore"], marker="^", s=55, color="#2ca02c", zorder=5, label="Enter Long")
    if not short_pts.empty:
        ax1.scatter(short_pts.index, short_pts["zscore"], marker="v", s=55, color="#d62728", zorder=5, label="Enter Short")
    if not exit_pts.empty:
        ax1.scatter(exit_pts.index, exit_pts["zscore"], marker="o", s=40, color="#111111", zorder=5, label="Mean Exit")
    if not stop_pts.empty:
        ax1.scatter(stop_pts.index, stop_pts["zscore"], marker="X", s=70, color="#ff7f0e", zorder=6, label="Stop-Loss")

    ax1.set_title(
        f"{stock_y} vs {stock_x} | Rolling Z-Score ({z_window}d) & OLS Beta ({beta_window}d)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax1.set_ylabel("Spread Z-Score")
    ax1.legend(loc="upper left", ncol=3, fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Panel 2: Executable Shifted Position (left axis) & Rolling Hedge Ratio (right axis)
    ax2.step(df.index, df["position"], where="post", color="#1f77b4", linewidth=1.4, label="Executable Position (shift 1)")
    ax2.fill_between(df.index, df["position"], 0, step="post", alpha=0.18, color="#1f77b4")
    ax2.set_yticks([-1, 0, 1])
    ax2.set_yticklabels(["Short (-1)", "Flat (0)", "Long (+1)"])
    ax2.set_ylabel("Position (t)")
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.3)

    ax2_beta = ax2.twinx()
    ax2_beta.plot(df.index, df["exec_hedge_ratio"], color="#ff7f0e", linestyle="--", linewidth=1.1, alpha=0.85, label="Exec Beta (shift 1)")
    ax2_beta.set_ylabel("Rolling Hedge Ratio", color="#ff7f0e")
    ax2_beta.tick_params(axis="y", labelcolor="#ff7f0e")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_beta.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate strictly causal rolling Z-score pairs-trading signals (with shift(1))."
    )
    parser.add_argument("--beta-window", type=int, default=DEFAULT_BETA_WINDOW, help="Rolling OLS hedge-ratio window (default=60).")
    parser.add_argument("--z-window", type=int, default=DEFAULT_Z_WINDOW, help="Rolling Z-score window (default=20).")
    parser.add_argument("--entry-z", type=float, default=DEFAULT_ENTRY_Z, help="Entry threshold |Z| > entry_z (default=2.0).")
    parser.add_argument("--exit-z", type=float, default=DEFAULT_EXIT_Z, help="Mean-reversion exit threshold |Z| < exit_z (default=0.5).")
    parser.add_argument("--stop-z", type=float, default=DEFAULT_STOP_Z, help="Stop-loss threshold |Z| > stop_z (default=3.5; <=0 disables).")
    parser.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK_DAYS, help="Most recent trading days (0 = full 5y, default=504).")
    parser.add_argument("--pair", nargs=2, metavar=("STOCK_Y", "STOCK_X"), help="Optional single pair to generate signals for.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stop_z = None if args.stop_z <= 0 else args.stop_z
    validate_parameters(args.beta_window, args.z_window, args.entry_z, args.exit_z, stop_z)

    SIGNALS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    full_prices = load_or_fetch_prices(csv_path=DATA_PATH)
    if args.lookback > 0 and len(full_prices) > args.lookback:
        # Include extra warmup rows before the lookback window so day 1 of lookback already has signals
        warmup = max(args.beta_window, args.z_window) + 5
        start_idx = max(0, len(full_prices) - args.lookback - warmup)
        prices = full_prices.iloc[start_idx:].copy()
    else:
        prices = full_prices.copy()

    pairs = [tuple(args.pair)] if args.pair else load_candidate_pairs()

    print(
        f"\nGenerating causal rolling signals | beta_window={args.beta_window}d, "
        f"z_window={args.z_window}d | entry=|Z|>{args.entry_z}, exit=|Z|<{args.exit_z}, "
        f"stop=|Z|>{stop_z}"
    )

    summary_rows: list[dict] = []
    saved_files: list[Path] = []

    for stock_y, stock_x in pairs:
        if stock_y not in prices.columns or stock_x not in prices.columns:
            raise KeyError(f"Pair ({stock_y}, {stock_x}) not found in {DATA_PATH}.")

        sig_df = generate_pair_signals(
            y=prices[stock_y],
            x=prices[stock_x],
            beta_window=args.beta_window,
            z_window=args.z_window,
            entry_z=args.entry_z,
            exit_z=args.exit_z,
            stop_z=stop_z,
        )

        # Run Chan's 60-day truncation check for look-ahead bias
        no_lookahead = verify_no_lookahead(
            y=prices[stock_y],
            x=prices[stock_x],
            cutoff_days=60,
            beta_window=args.beta_window,
            z_window=args.z_window,
            entry_z=args.entry_z,
            exit_z=args.exit_z,
            stop_z=stop_z,
        )

        # Trim to requested lookback period after warmup
        if args.lookback > 0 and len(sig_df) > args.lookback:
            sig_df = sig_df.iloc[-args.lookback :].copy()

        y_clean = stock_y.replace(".NS", "")
        x_clean = stock_x.replace(".NS", "")
        csv_path = SIGNALS_DIR / f"signals_{y_clean}_{x_clean}.csv"
        plot_path = PLOTS_DIR / f"signals_{y_clean}_{x_clean}.png"

        sig_df.to_csv(csv_path)
        plot_pair_signals(
            signals_df=sig_df,
            stock_y=stock_y,
            stock_x=stock_x,
            entry_z=args.entry_z,
            exit_z=args.exit_z,
            stop_z=stop_z,
            beta_window=args.beta_window,
            z_window=args.z_window,
            save_path=plot_path,
        )
        saved_files.extend([csv_path, plot_path])

        stats = summarize_signals(sig_df, stock_y, stock_x)
        stats["lookahead_check"] = "PASS" if no_lookahead else "FAIL"
        summary_rows.append(stats)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_PATH, index=False)

    print("\n=== Rolling Z-Score Signal Summary (Strict shift(1)) ===")
    print(
        summary_df.to_string(
            index=False,
            float_format=lambda v: f"{v:.2f}",
        )
    )

    print("\nSaved outputs:")
    print(f"  - Summary CSV : {SUMMARY_PATH}")
    for path in saved_files:
        print(f"  - File        : {path}")


if __name__ == "__main__":
    main()