import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
from pyparsing import results
matplotlib.use("Agg")  # Headless backend for saving charts cleanly in Git Bash
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint
from statsmodels.stats.multitest import multipletests

from data_loader import fetch_daily_closes

# 15 liquid NSE large-cap stocks across 5 sectors (3 peers per sector)
SECTOR_UNIVERSE: dict[str, list[str]] = {
    "Private Banking": ["HDFCBANK.NS", "ICICIBANK.NS", "KOTAKBANK.NS"],
    "PSU Banking": ["SBIN.NS", "BANKBARODA.NS", "PNB.NS"],
    "IT Services": ["TCS.NS", "INFY.NS", "HCLTECH.NS"],
    "Metals": ["TATASTEEL.NS", "JSWSTEEL.NS", "HINDALCO.NS"],
    "Pharma": ["SUNPHARMA.NS", "CIPLA.NS", "DRREDDY.NS"],
}

TICKERS: list[str] = [t for group in SECTOR_UNIVERSE.values() for t in group]
TICKER_TO_SECTOR: dict[str, str] = {
    ticker: sector
    for sector, tickers in SECTOR_UNIVERSE.items()
    for ticker in tickers
}

DATA_PATH = Path("data") / "nse_15stocks_5y_close.csv"
ALL_RESULTS_PATH = Path("data") / "cointegration_results.csv"
TOP3_RESULTS_PATH = Path("data") / "top3_cointegrated_pairs.csv"
PLOTS_DIR = Path("plots")

ALPHA = 0.05
DEFAULT_LOOKBACK_DAYS = 504  # ~2 trading years (use 0 for full 5-year sample)
MIN_HALF_LIFE = 1.0
MAX_HALF_LIFE = 60.0


def load_or_fetch_prices(
    tickers: list[str] = TICKERS,
    csv_path: Path = DATA_PATH,
    period: str = "5y",
    refresh: bool = False,
) -> pd.DataFrame:
    """Load cached NSE closes if available, otherwise fetch via data_loader.py."""
    if csv_path.exists() and not refresh:
        prices = pd.read_csv(csv_path, index_col="Date", parse_dates=True).sort_index()
        missing = [t for t in tickers if t not in prices.columns]
        if not missing:
            return prices[tickers].dropna()

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {period} daily closes for {len(tickers)} NSE tickers...")
    prices = fetch_daily_closes(tickers, period=period)
    prices.to_csv(csv_path)
    print(f"Saved {len(prices)} trading days to {csv_path}")
    return prices


def estimate_hedge_ratio_and_spread(
    y: pd.Series, x: pd.Series
) -> tuple[float, float, pd.Series]:
    """Fit OLS Y = alpha + beta * X + eps and return (alpha, beta, spread = Y - beta * X)."""
    aligned = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    if len(aligned) < 30:
        raise ValueError(f"Need at least 30 observations; got {len(aligned)}.")

    X_design = sm.add_constant(aligned["x"].to_numpy())
    ols_res = sm.OLS(aligned["y"].to_numpy(), X_design).fit()
    intercept = float(ols_res.params[0])
    hedge_ratio = float(ols_res.params[1])

    spread = aligned["y"] - hedge_ratio * aligned["x"]
    return intercept, hedge_ratio, spread


def compute_ou_half_life(spread: pd.Series) -> dict:
    """Estimate Ornstein-Uhlenbeck mean-reversion speed and half-life (Chan Ex. 7.5).

    Fits: delta_z_t = c + lambda * z_{t-1} + err_t
    Half-life = -ln(2) / lambda if lambda < 0 else np.inf.
    """
    clean = pd.Series(spread).dropna()
    if len(clean) < 20:
        raise ValueError(f"OU half-life requires at least 20 points; got {len(clean)}.")

    prev_z = clean.shift(1).iloc[1:].to_numpy()
    dz = clean.diff().iloc[1:].to_numpy()

    X_design = sm.add_constant(prev_z)
    model = sm.OLS(dz, X_design).fit()
    c = float(model.params[0])
    lam = float(model.params[1])

    if lam < 0:
        half_life = float(-np.log(2.0) / lam)
        mu = float(-c / lam)
        is_mean_reverting = True
    else:
        half_life = float("inf")
        mu = float(clean.mean())
        is_mean_reverting = False

    return {
        "ou_lambda": lam,
        "ou_theta": -lam,
        "ou_mu": mu,
        "half_life_days": half_life,
        "is_mean_reverting": is_mean_reverting,
    }


def test_pair_cointegration(
    y: pd.Series, x: pd.Series, alpha: float = ALPHA
) -> dict:
    """Run Engle-Granger cointegration test (statsmodels coint) + OU half-life."""
    aligned = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    if len(aligned) < 30:
        raise ValueError(f"Need at least 30 aligned rows; got {len(aligned)}.")

    # Engle-Granger test with constant in cointegrating regression (matches OLS w/ intercept)
    coint_t, p_value, crit_values = coint(
        aligned["y"], aligned["x"], trend="c", autolag="aic"
    )

    intercept, hedge_ratio, spread = estimate_hedge_ratio_and_spread(
        aligned["y"], aligned["x"]
    )
    ou_stats = compute_ou_half_life(spread)

    # Daily log-return correlation for contrast (correlation != cointegration)
    log_rets = np.log(aligned / aligned.shift(1)).dropna()
    return_corr = float(log_rets["y"].corr(log_rets["x"]))

    return {
        "n_obs": int(len(aligned)),
        "coint_t_stat": float(coint_t),
        "p_value": float(p_value),
        "crit_1pct": float(crit_values[0]),
        "crit_5pct": float(crit_values[1]),
        "crit_10pct": float(crit_values[2]),
        "is_cointegrated": bool(p_value < alpha),
        "hedge_ratio": hedge_ratio,
        "intercept": intercept,
        "return_corr": return_corr,
        "ou_lambda": ou_stats["ou_lambda"],
        "half_life_days": ou_stats["half_life_days"],
        "is_mean_reverting": ou_stats["is_mean_reverting"],
    }


def scan_universe(
    prices: pd.DataFrame,
    sector_map: dict[str, str] | None = None,
    alpha: float = ALPHA,
    same_sector_only: bool = False,
) -> pd.DataFrame:
    """Scan all unique pairs in `prices` with Engle-Granger coint + OU half-life."""
    sector_map = sector_map or {}
    rows: list[dict] = []

    for stock_y, stock_x in combinations(prices.columns, 2):
        sec_y = sector_map.get(stock_y, "Unknown")
        sec_x = sector_map.get(stock_x, "Unknown")
        same_sector = (sec_y == sec_x) and (sec_y != "Unknown")

        if same_sector_only and not same_sector:
            continue

        res = test_pair_cointegration(prices[stock_y], prices[stock_x], alpha=alpha)
        rows.append(
            {
                "Stock_Y": stock_y,
                "Stock_X": stock_x,
                "Sector_Y": sec_y,
                "Sector_X": sec_x,
                "Same_Sector": same_sector,
                **res,
            }
        )

    results = pd.DataFrame(rows)
    if results.empty:
        return results

    results = results.sort_values(
        by=["p_value", "half_life_days"], ascending=[True, True]
    ).reset_index(drop=True)

    _, p_fdr, _, _ = multipletests(results["p_value"], alpha=alpha, method="fdr_bh")
    results["p_value_fdr"] = p_fdr
    return results


def rank_top_pairs(
    results: pd.DataFrame,
    top_n: int = 3,
    alpha: float = ALPHA,
    min_half_life: float = MIN_HALF_LIFE,
    max_half_life: float = MAX_HALF_LIFE,
) -> tuple[pd.DataFrame, bool]:
    """Select top N cointegrated pairs with tradable OU half-life.

    Returns (top_df, strict_filter_met). If fewer than top_n pairs pass strict filters,
    falls back to lowest p-values with finite half-life and sets strict_filter_met=False.
    """
    positive_beta = results[results["hedge_ratio"] > 0]
    strict = positive_beta[
        (positive_beta["p_value"] < alpha)
        & (positive_beta["half_life_days"] >= min_half_life)
        & (positive_beta["half_life_days"] <= max_half_life)
    ]

    if len(strict) >= top_n:
        return strict.head(top_n).copy().reset_index(drop=True), True

    remaining = positive_beta.loc[~positive_beta.index.isin(strict.index)]
    combined = pd.concat([strict, remaining], ignore_index=True)
    return combined.head(top_n).copy().reset_index(drop=True), False


def plot_pvalue_heatmap(
    results: pd.DataFrame, tickers: list[str], save_path: Path, alpha: float = ALPHA
) -> None:
    """Save an N x N Engle-Granger p-value heatmap."""
    n = len(tickers)
    matrix = pd.DataFrame(np.nan, index=tickers, columns=tickers)
    for _, row in results.iterrows():
        y, x, p = row["Stock_Y"], row["Stock_X"], row["p_value"]
        matrix.loc[y, x] = p
        matrix.loc[x, y] = p

    labels = [t.replace(".NS", "") for t in tickers]
    data = matrix.to_numpy()

    fig, ax = plt.subplots(figsize=(12, 10))
    cmap = plt.cm.RdYlGn_r.copy()
    cmap.set_bad(color="#e6e6e6")

    im = ax.imshow(data, cmap=cmap, vmin=0.0, vmax=0.25)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Engle-Granger p-value (capped at 0.25 for contrast)")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)

    for i in range(n):
        for j in range(n):
            val = data[i, j]
            if np.isnan(val):
                continue
            weight = "bold" if val < alpha else "normal"
            color = "white" if (val < 0.04 or val > 0.21) else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5, fontweight=weight, color=color)

    ax.set_title(
        f"Pairwise Engle-Granger Cointegration p-values (Bold < {alpha:.2f})",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_top_spreads(
    prices: pd.DataFrame, top_pairs: pd.DataFrame, save_path: Path
) -> None:
    """Plot spread & +/- 2 sigma bands for the Top N ranked pairs."""
    n_pairs = len(top_pairs)
    if n_pairs == 0:
        return

    fig, axes = plt.subplots(n_pairs, 1, figsize=(11, 3.6 * n_pairs), sharex=True)
    if n_pairs == 1:
        axes = [axes]

    for idx, (ax, (_, row)) in enumerate(zip(axes, top_pairs.iterrows()), start=1):
        y_name, x_name = row["Stock_Y"], row["Stock_X"]
        beta = row["hedge_ratio"]
        spread = prices[y_name] - beta * prices[x_name]
        mean = spread.mean()
        std = spread.std()

        ax.plot(spread.index, spread, color="#1f77b4", linewidth=1.3, label="Spread (Y - beta*X)")
        ax.axhline(mean, color="black", linestyle="--", linewidth=1.0, label=f"Mean ({mean:.1f})")
        ax.axhline(mean + 2 * std, color="#d62728", linestyle=":", linewidth=1.0, label="+/- 2 Sigma")
        ax.axhline(mean - 2 * std, color="#d62728", linestyle=":", linewidth=1.0)

        hl_str = f"{row['half_life_days']:.1f}d" if np.isfinite(row["half_life_days"]) else "inf"
        sector_tag = "Same-Sector" if row["Same_Sector"] else f"{row['Sector_Y']} / {row['Sector_X']}"
        ax.set_title(
            f"#{idx}: {y_name} - {beta:.2f}*{x_name} ({sector_tag}) | "
            f"p = {row['p_value']:.4f} | OU Half-Life = {hl_str}",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_ylabel("Spread (INR)")
        ax.legend(loc="upper left", fontsize=8.5)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scan an NSE sector universe for Engle-Granger cointegration & OU half-life."
    )
    parser.add_argument(
        "--lookback",
        type=int,
        default=DEFAULT_LOOKBACK_DAYS,
        help="Trading days to scan from most recent date (0 = full 5y history, default = 504).",
    )
    parser.add_argument(
        "--same-sector-only",
        action="store_true",
        help="Restrict scan to pairs within the same sector.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force fresh download from Yahoo Finance instead of reading cached CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    ALL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    full_prices = load_or_fetch_prices(refresh=args.refresh)
    if args.lookback > 0 and len(full_prices) > args.lookback:
        prices = full_prices.iloc[-args.lookback :].copy()
    else:
        prices = full_prices.copy()

    print(
        f"\nScanning {len(prices.columns)} stocks over {len(prices)} trading days "
        f"({prices.index.min().date()} -> {prices.index.max().date()})"
    )
    if args.same_sector_only:
        print("Mode: Same-sector pairs only")
    else:
        print(f"Mode: All pairwise combinations ({len(prices.columns) * (len(prices.columns) - 1) // 2} pairs)")

    results = scan_universe(
        prices=prices,
        sector_map=TICKER_TO_SECTOR,
        alpha=ALPHA,
        same_sector_only=args.same_sector_only,
    )
    top3, strict_met = rank_top_pairs(results, top_n=3, alpha=ALPHA)

    results.to_csv(ALL_RESULTS_PATH, index=False)
    top3.to_csv(TOP3_RESULTS_PATH, index=False)

    n_sig = int(results["is_cointegrated"].sum())
    n_same_sig = int((results["is_cointegrated"] & results["Same_Sector"]).sum())
    print(f"\nSignificant pairs (p < {ALPHA}): {n_sig} / {len(results)} total ({n_same_sig} same-sector)")

    display_cols = [
        "Stock_Y",
        "Stock_X",
        "Same_Sector",
        "coint_t_stat",
        "p_value",
        "p_value_fdr",
        "hedge_ratio",
        "half_life_days",
        "return_corr",
    ]

    print("\n=== Top 10 Pairs by Engle-Granger p-value ===")
    print(
        results[display_cols]
        .head(10)
        .to_string(
            index=False,
            float_format=lambda v: f"{v:.4f}",
        )
    )

    print(f"\n=== Ranked Top 3 Cointegrated Pairs (p < {ALPHA}, HL in [{MIN_HALF_LIFE:.0f}d, {MAX_HALF_LIFE:.0f}d]) ===")
    if not strict_met:
        print(
            "Note: Fewer than 3 pairs met BOTH strict filters (p < 0.05 and tradable half-life); "
            "showing best available candidates."
        )
    print(
        top3[display_cols].to_string(
            index=False,
            float_format=lambda v: f"{v:.4f}",
        )
    )

    # Save charts
    heatmap_path = PLOTS_DIR / "cointegration_pvalue_heatmap.png"
    spreads_path = PLOTS_DIR / "top3_cointegrated_spreads.png"
    if not args.same_sector_only:
        plot_pvalue_heatmap(results, list(prices.columns), heatmap_path, alpha=ALPHA)
    plot_top_spreads(prices, top3, spreads_path)

    print(f"\nSaved outputs:")
    print(f"  - Full results : {ALL_RESULTS_PATH}")
    print(f"  - Top 3 pairs  : {TOP3_RESULTS_PATH}")
    if not args.same_sector_only:
        print(f"  - Heatmap      : {heatmap_path}")
    print(f"  - Top 3 spreads: {spreads_path}")


if __name__ == "__main__":
    main()