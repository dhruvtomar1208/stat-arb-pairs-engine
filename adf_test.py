from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller

from data_loader import fetch_daily_closes

DATA_PATH = Path("data") / "nse_5pairs_5y_close.csv"
ALPHA = 0.05

# 5 same-sector NSE pairs (starts with your 2 existing Project #1 pairs)
PAIRS: list[tuple[str, str, str]] = [
    ("HDFCBANK.NS", "ICICIBANK.NS", "Private Banking"),
    ("TCS.NS", "INFY.NS", "IT Services"),
    ("SBIN.NS", "BANKBARODA.NS", "PSU Banking"),
    ("TATASTEEL.NS", "JSWSTEEL.NS", "Metals (Steel)"),
    ("SUNPHARMA.NS", "CIPLA.NS", "Pharma"),
]

ALL_TICKERS: list[str] = list(
    dict.fromkeys(ticker for t1, t2, _ in PAIRS for ticker in (t1, t2))
)


def load_or_fetch_prices(
    path: Path, tickers: list[str], period: str = "5y"
) -> pd.DataFrame:
    """Load cached 5-pair CSV if complete; otherwise download via data_loader."""
    if path.exists():
        cached = pd.read_csv(path, index_col="Date", parse_dates=True).sort_index()
        if all(t in cached.columns for t in tickers) and not cached.empty:
            return cached[tickers]

    print(f"Downloading {period} daily closes for {len(tickers)} NSE tickers...")
    prices = fetch_daily_closes(tickers, period=period)
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path)
    print(f"Saved {len(prices)} trading days to {path}\n")
    return prices


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns: ln(P_t / P_{t-1})."""
    return np.log(prices / prices.shift(1)).dropna()


def compute_ols_spread(
    y: pd.Series, x: pd.Series
) -> tuple[pd.Series, float, float]:
    """
    Estimate OLS hedge ratio beta from Y = alpha + beta * X + eps,
    and return (spread = Y - beta * X, beta, alpha).
    """
    aligned = pd.concat([y, x], axis=1).dropna()
    y_clean = aligned.iloc[:, 0]
    x_clean = aligned.iloc[:, 1]

    x_with_const = sm.add_constant(x_clean)
    model = sm.OLS(y_clean, x_with_const).fit()

    intercept = float(model.params.iloc[0])
    hedge_ratio = float(model.params.iloc[1])
    spread = y_clean - hedge_ratio * x_clean
    return spread, hedge_ratio, intercept


def run_adf_test(series: pd.Series, alpha: float = ALPHA) -> dict:
    """Run Augmented Dickey-Fuller test (with constant, AIC lag selection)."""
    clean = pd.Series(series).dropna()
    if len(clean) < 20:
        raise ValueError(
            f"ADF test requires at least 20 observations; got {len(clean)}."
        )
    if clean.nunique() <= 1:
        raise ValueError("Series is constant; ADF test is undefined.")

    res = adfuller(clean, regression="c", autolag="AIC", result_object=True)
    is_stationary = bool(res.pvalue < alpha)

    return {
        "adf_stat": float(res.statistic),
        "p_value": float(res.pvalue),
        "used_lag": int(res.lags),
        "n_obs": int(res.nobs),
        "crit_1pct": float(res.critical_values["1%"]),
        "crit_5pct": float(res.critical_values["5%"]),
        "crit_10pct": float(res.critical_values["10%"]),
        "is_stationary": is_stationary,
        "verdict": "Stationary" if is_stationary else "Non-Stationary",
    }


def evaluate_all_series(
    prices: pd.DataFrame,
    pairs: list[tuple[str, str, str]],
    alpha: float = ALPHA,
) -> pd.DataFrame:
    """Run ADF across raw prices, daily log returns, and OLS spreads."""
    log_returns = compute_log_returns(prices)
    rows: list[dict] = []

    # 1. Raw Prices
    for ticker in prices.columns:
        res = run_adf_test(prices[ticker], alpha=alpha)
        rows.append(
            {
                "Category": "Raw Price",
                "Series": ticker,
                "Hedge Ratio": np.nan,
                "ADF Stat": res["adf_stat"],
                "p-value": res["p_value"],
                "1% Crit": res["crit_1pct"],
                "5% Crit": res["crit_5pct"],
                "10% Crit": res["crit_10pct"],
                "Lags": res["used_lag"],
                "Verdict": res["verdict"],
            }
        )

    # 2. Daily Log Returns
    for ticker in log_returns.columns:
        res = run_adf_test(log_returns[ticker], alpha=alpha)
        rows.append(
            {
                "Category": "Log Return",
                "Series": ticker,
                "Hedge Ratio": np.nan,
                "ADF Stat": res["adf_stat"],
                "p-value": res["p_value"],
                "1% Crit": res["crit_1pct"],
                "5% Crit": res["crit_5pct"],
                "10% Crit": res["crit_10pct"],
                "Lags": res["used_lag"],
                "Verdict": res["verdict"],
            }
        )

    # 3. OLS Price Spreads (Y - beta * X)
    for t1, t2, sector in pairs:
        spread, beta, _ = compute_ols_spread(prices[t1], prices[t2])
        res = run_adf_test(spread, alpha=alpha)
        rows.append(
            {
                "Category": "OLS Spread",
                "Series": f"{t1} - {beta:.2f}*{t2} ({sector})",
                "Hedge Ratio": beta,
                "ADF Stat": res["adf_stat"],
                "p-value": res["p_value"],
                "1% Crit": res["crit_1pct"],
                "5% Crit": res["crit_5pct"],
                "10% Crit": res["crit_10pct"],
                "Lags": res["used_lag"],
                "Verdict": res["verdict"],
            }
        )

    return pd.DataFrame(rows)


def print_summary_tables(results: pd.DataFrame) -> None:
    """Print grouped ADF results with p-values and critical values."""
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)

    for category in ["Raw Price", "Log Return", "OLS Spread"]:
        subset = results[results["Category"] == category].drop(columns=["Category"])
        if category != "OLS Spread":
            subset = subset.drop(columns=["Hedge Ratio"])

        formatted = subset.copy()
        for col in ["ADF Stat", "1% Crit", "5% Crit", "10% Crit"]:
            formatted[col] = formatted[col].map(lambda v: f"{v:8.3f}")
        formatted["p-value"] = formatted["p-value"].map(lambda v: f"{v:.4e}" if v < 1e-3 else f"{v:.4f}")
        if "Hedge Ratio" in formatted.columns:
            formatted["Hedge Ratio"] = formatted["Hedge Ratio"].map(lambda v: f"{v:.4f}")

        print(f"\n=== ADF Test Results: {category} (alpha = {ALPHA}) ===")
        print(formatted.to_string(index=False))

    counts = results.groupby(["Category", "Verdict"]).size().unstack(fill_value=0)
    print("\n=== Stationary vs Non-Stationary Count ===")
    print(counts.to_string())


def main() -> None:
    prices = load_or_fetch_prices(DATA_PATH, ALL_TICKERS, period="5y")
    print(
        f"Loaded {len(prices)} trading days "
        f"({prices.index.min().date()} -> {prices.index.max().date()})"
    )
    results = evaluate_all_series(prices, PAIRS, alpha=ALPHA)
    print_summary_tables(results)


if __name__ == "__main__":
    main()