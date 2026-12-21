from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Saves plots cleanly to disk without hanging in Git Bash
import matplotlib.pyplot as plt

DATA_PATH = Path("data") / "nse_pairs_5y_close.csv"
PLOTS_DIR = Path("plots")
TRADING_DAYS = 252
ROLLING_WINDOW = 60

PAIRS = [
    ("HDFCBANK.NS", "ICICIBANK.NS", "Banking Pair: HDFC Bank vs ICICI Bank"),
    ("TCS.NS", "INFY.NS", "IT Pair: TCS vs Infosys"),
]


def load_prices(path: Path) -> pd.DataFrame:
    """Load saved CSV of daily adjusted closing prices."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python data_loader.py` first."
        )
    prices = pd.read_csv(path, index_col="Date", parse_dates=True)
    return prices.sort_index()


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns: ln(P_t / P_{t-1})."""
    return np.log(prices / prices.shift(1)).dropna()


def compute_summary_stats(log_returns: pd.DataFrame) -> pd.DataFrame:
    """Compute annualized log return and annualized volatility per ticker."""
    ann_return = log_returns.mean() * TRADING_DAYS
    ann_vol = log_returns.std() * np.sqrt(TRADING_DAYS)

    summary = pd.DataFrame({
        "Daily Mean (%)": log_returns.mean() * 100,
        "Daily Vol (%)": log_returns.std() * 100,
        "Annualized Return (%)": ann_return * 100,
        "Annualized Vol (%)": ann_vol * 100,
    })
    return summary


def plot_normalized_prices(prices: pd.DataFrame, save_path: Path) -> None:
    """Plot prices rebased to 100 on Day 1, one subplot per pair."""
    normalized = (prices / prices.iloc[0]) * 100.0

    fig, axes = plt.subplots(len(PAIRS), 1, figsize=(11, 7), sharex=True)
    for ax, (t1, t2, title) in zip(axes, PAIRS):
        ax.plot(normalized.index, normalized[t1], label=t1, linewidth=1.6)
        ax.plot(normalized.index, normalized[t2], label=t2, linewidth=1.6)
        ax.axhline(100, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.set_title(f"{title} — Normalized Price (Base = 100)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Indexed Price")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_rolling_correlation(log_returns: pd.DataFrame, save_path: Path) -> None:
    """Plot 60-day rolling correlation of daily log returns for each pair."""
    fig, axes = plt.subplots(len(PAIRS), 1, figsize=(11, 7), sharex=True)

    for ax, (t1, t2, title) in zip(axes, PAIRS):
        rolling_corr = log_returns[t1].rolling(window=ROLLING_WINDOW).corr(log_returns[t2])
        overall_corr = log_returns[t1].corr(log_returns[t2])

        ax.plot(rolling_corr.index, rolling_corr, label=f"{ROLLING_WINDOW}d Rolling Corr", color="#1f77b4", linewidth=1.4)
        ax.axhline(overall_corr, color="#d62728", linestyle="--", linewidth=1.1, label=f"Full-Period Corr ({overall_corr:.2f})")
        ax.axhline(0.0, color="black", linestyle=":", linewidth=0.8, alpha=0.6)
        ax.set_ylim(-0.3, 1.05)
        ax.set_title(f"{title} — {ROLLING_WINDOW}-Day Rolling Log-Return Correlation", fontsize=11, fontweight="bold")
        ax.set_ylabel("Correlation")
        ax.legend(loc="lower left")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    prices = load_prices(DATA_PATH)
    log_returns = compute_log_returns(prices)
    summary = compute_summary_stats(log_returns)

    print("=== Summary Statistics (5-Year Daily Log Returns) ===")
    print(summary.round(2).to_string())

    print(f"\n=== Pair Correlations (Full Period vs Latest {ROLLING_WINDOW}d) ===")
    for t1, t2, title in PAIRS:
        full_corr = log_returns[t1].corr(log_returns[t2])
        latest_rolling = log_returns[t1].rolling(ROLLING_WINDOW).corr(log_returns[t2]).iloc[-1]
        print(f"{t1} vs {t2}: Full = {full_corr:.3f} | Latest {ROLLING_WINDOW}d = {latest_rolling:.3f}")

    norm_plot_path = PLOTS_DIR / "normalized_prices.png"
    corr_plot_path = PLOTS_DIR / "rolling_60d_correlation.png"

    plot_normalized_prices(prices, norm_plot_path)
    plot_rolling_correlation(log_returns, corr_plot_path)

    print(f"\nSaved plots to:\n  - {norm_plot_path}\n  - {corr_plot_path}")


if __name__ == "__main__":
    main()