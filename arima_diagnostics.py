import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Headless backend for clean chart export
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA

from cointegration import (
    DATA_PATH,
    DEFAULT_LOOKBACK_DAYS,
    TOP3_RESULTS_PATH,
    estimate_hedge_ratio_and_spread,
    load_or_fetch_prices,
)

SUMMARY_PATH = Path("data") / "arima_diagnostics_summary.csv"
PLOTS_DIR = Path("plots")

ALPHA = 0.05
DEFAULT_ACF_LAGS = 30
LB_LAGS = [5, 10, 20]


def fit_ar1_model(spread: pd.Series) -> dict:
    """Fit an AR(1) model via statsmodels ARIMA(1, 0, 0) and estimate mean-reversion speed.

    Model: (z_t - mu) = phi_1 * (z_{t-1} - mu) + eps_t
    Exact OU mapping (dt = 1 day): phi_1 = exp(-theta) => theta = -ln(phi_1).
    """
    clean = pd.Series(spread).dropna()
    if len(clean) < 30:
        raise ValueError(f"AR(1) fit requires at least 30 observations; got {len(clean)}.")
    if clean.nunique() <= 1:
        raise ValueError("Spread series is constant; AR(1) fit is undefined.")

    # Use RangeIndex series so statsmodels does not emit missing-frequency warnings on NSE dates
    values = pd.Series(clean.to_numpy(dtype=float))
    model = ARIMA(values, order=(1, 0, 0), trend="c")
    fitted = model.fit()

    mu = float(fitted.params["const"])
    phi1 = float(fitted.params["ar.L1"])
    sigma2 = float(fitted.params["sigma2"])
    phi1_se = float(fitted.bse["ar.L1"])
    phi1_pvalue = float(fitted.pvalues["ar.L1"])

    # Drop t=0 state-space initialization residual (y_0 - mu) to keep pure 1-step innovations
    residuals = pd.Series(
        fitted.resid.iloc[1:].to_numpy(dtype=float),
        index=clean.index[1:],
        name="ar1_residuals",
    )

    # Mean-reversion speed & half-life
    if 0.0 < phi1 < 1.0:
        theta_exact = float(-np.log(phi1))
        half_life_ar1 = float(np.log(2.0) / theta_exact)
        lambda_discrete = float(phi1 - 1.0)
        half_life_euler = float(-np.log(2.0) / lambda_discrete)
        is_mean_reverting = True
    elif phi1 <= 0.0:
        # Oscillatory over-correction in 1 step (non-monotone continuous OU)
        theta_exact = float("inf")
        half_life_ar1 = 0.0
        lambda_discrete = float(phi1 - 1.0)
        half_life_euler = float(-np.log(2.0) / lambda_discrete)
        is_mean_reverting = True
    else:
        theta_exact = 0.0
        half_life_ar1 = float("inf")
        lambda_discrete = float(phi1 - 1.0)
        half_life_euler = float("inf")
        is_mean_reverting = False

    return {
        "n_obs": int(len(clean)),
        "mu": mu,
        "phi1": phi1,
        "phi1_se": phi1_se,
        "phi1_pvalue": phi1_pvalue,
        "sigma": float(np.sqrt(max(sigma2, 0.0))),
        "theta_exact": theta_exact,
        "half_life_ar1": half_life_ar1,
        "lambda_discrete": lambda_discrete,
        "half_life_euler": half_life_euler,
        "is_mean_reverting": is_mean_reverting,
        "aic": float(fitted.aic),
        "bic": float(fitted.bic),
        "residuals": residuals,
    }


def run_ljung_box_test(
    residuals: pd.Series,
    lags: list[int] | None = None,
    alpha: float = ALPHA,
    model_df: int = 1,
) -> pd.DataFrame:
    """Test residuals for white noise using the Ljung-Box Q-test.

    H0: No autocorrelation up to lag h (white noise).
    Rejects white noise when lb_pvalue < alpha.
    """
    clean = pd.Series(residuals).dropna()
    target_lags = lags or LB_LAGS
    valid_lags = [lag for lag in target_lags if model_df < lag < len(clean)]
    if not valid_lags:
        raise ValueError(
            f"No valid Ljung-Box lags for n={len(clean)} and model_df={model_df}."
        )

    lb_df = acorr_ljungbox(clean, lags=valid_lags, model_df=model_df, return_df=True)
    lb_df["is_white_noise"] = lb_df["lb_pvalue"] >= alpha
    return lb_df


def plot_spread_diagnostics(
    spread: pd.Series,
    ar1_res: dict,
    lb_df: pd.DataFrame,
    pair_title: str,
    save_path: Path,
    lags: int = DEFAULT_ACF_LAGS,
) -> None:
    """Save a 2x2 diagnostic figure: Spread ACF/PACF + AR(1) residuals & residual ACF."""
    residuals = ar1_res["residuals"]
    max_spread_lags = min(lags, len(spread) // 2 - 2)
    max_resid_lags = min(lags, len(residuals) // 2 - 2)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    # 1. Spread ACF
    plot_acf(spread.dropna(), lags=max_spread_lags, zero=False, ax=axes[0, 0])
    axes[0, 0].set_title(f"Spread ACF (Expect slow decay ~ phi^k)")
    axes[0, 0].set_xlabel("Lag (trading days)")
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Spread PACF
    plot_pacf(
        spread.dropna(), lags=max_spread_lags, zero=False, method="ywm", ax=axes[0, 1]
    )
    axes[0, 1].set_title(
        f"Spread PACF (Expect Lag-1 spike ~ {ar1_res['phi1']:.3f}, cutoff after)"
    )
    axes[0, 1].set_xlabel("Lag (trading days)")
    axes[0, 1].grid(True, alpha=0.3)

    # 3. AR(1) Residuals over time
    axes[1, 0].plot(residuals.index, residuals, color="#1f77b4", linewidth=0.9)
    axes[1, 0].axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    axes[1, 0].axhline(
        2.0 * ar1_res["sigma"], color="#d62728", linestyle=":", linewidth=0.9, label="+/- 2 sigma"
    )
    axes[1, 0].axhline(-2.0 * ar1_res["sigma"], color="#d62728", linestyle=":", linewidth=0.9)
    axes[1, 0].set_title("AR(1) 1-Step Residuals Over Time")
    axes[1, 0].set_xlabel("Date")
    axes[1, 0].set_ylabel("Residual (INR)")
    axes[1, 0].legend(loc="upper left", fontsize=8.5)
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Residual ACF + Ljung-Box annotation
    plot_acf(residuals, lags=max_resid_lags, zero=False, ax=axes[1, 1])
    lb10_p = float(lb_df.loc[10, "lb_pvalue"]) if 10 in lb_df.index else float(lb_df["lb_pvalue"].iloc[-1])
    lb20_p = float(lb_df.loc[20, "lb_pvalue"]) if 20 in lb_df.index else float(lb_df["lb_pvalue"].iloc[-1])
    verdict = "White Noise (PASS)" if lb20_p >= ALPHA else "Autocorrelated (FAIL)"
    axes[1, 1].set_title(
        f"AR(1) Residual ACF | LB(10) p={lb10_p:.3f}, LB(20) p={lb20_p:.3f} [{verdict}]"
    )
    axes[1, 1].set_xlabel("Lag (trading days)")
    axes[1, 1].grid(True, alpha=0.3)

    hl_str = (
        f"{ar1_res['half_life_ar1']:.1f}d"
        if np.isfinite(ar1_res["half_life_ar1"])
        else "inf"
    )
    fig.suptitle(
        f"ARIMA(1,0,0) Diagnostics: {pair_title} | "
        f"phi_1 = {ar1_res['phi1']:.4f} | theta = {ar1_res['theta_exact']:.4f}/day | "
        f"Half-Life = {hl_str}",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def load_candidate_pairs(top3_path: Path = TOP3_RESULTS_PATH) -> list[tuple[str, str]]:
    """Load Top 3 ranked pairs from cointegration.py, or fall back to primary NSE pair."""
    if top3_path.exists():
        df = pd.read_csv(top3_path)
        if {"Stock_Y", "Stock_X"}.issubset(df.columns) and not df.empty:
            return list(zip(df["Stock_Y"].astype(str), df["Stock_X"].astype(str)))

    return [
        ("ICICIBANK.NS", "KOTAKBANK.NS"),
        ("JSWSTEEL.NS", "HINDALCO.NS"),
        ("TCS.NS", "INFY.NS"),
    ]


def diagnose_pair(
    prices: pd.DataFrame,
    stock_y: str,
    stock_x: str,
    alpha: float = ALPHA,
) -> dict:
    """Compute OLS spread, fit AR(1), and run Ljung-Box white-noise test for a pair."""
    intercept, hedge_ratio, spread = estimate_hedge_ratio_and_spread(
        prices[stock_y], prices[stock_x]
    )
    ar1_res = fit_ar1_model(spread)
    lb_df = run_ljung_box_test(ar1_res["residuals"], lags=LB_LAGS, alpha=alpha, model_df=1)

    return {
        "Stock_Y": stock_y,
        "Stock_X": stock_x,
        "intercept": intercept,
        "hedge_ratio": hedge_ratio,
        "spread": spread,
        "ar1": ar1_res,
        "ljung_box": lb_df,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ACF/PACF, AR(1) mean-reversion, and Ljung-Box diagnostics on Project #1 spreads."
    )
    parser.add_argument(
        "--lookback",
        type=int,
        default=DEFAULT_LOOKBACK_DAYS,
        help="Most recent trading days to analyze (0 = full 5y history, default = 504).",
    )
    parser.add_argument(
        "--lags",
        type=int,
        default=DEFAULT_ACF_LAGS,
        help="Number of lags to display in ACF/PACF plots (default = 30).",
    )
    parser.add_argument(
        "--pair",
        nargs=2,
        metavar=("STOCK_Y", "STOCK_X"),
        help="Optional single pair to diagnose (e.g. --pair ICICIBANK.NS KOTAKBANK.NS).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

    full_prices = load_or_fetch_prices(csv_path=DATA_PATH)
    if args.lookback > 0 and len(full_prices) > args.lookback:
        prices = full_prices.iloc[-args.lookback :].copy()
    else:
        prices = full_prices.copy()

    pairs = [tuple(args.pair)] if args.pair else load_candidate_pairs()

    print(
        f"\nRunning AR(1) & Ljung-Box diagnostics over {len(prices)} trading days "
        f"({prices.index.min().date()} -> {prices.index.max().date()})"
    )

    summary_rows: list[dict] = []
    saved_plots: list[Path] = []

    for stock_y, stock_x in pairs:
        if stock_y not in prices.columns or stock_x not in prices.columns:
            raise KeyError(f"Pair ({stock_y}, {stock_x}) not found in {DATA_PATH}.")

        diag = diagnose_pair(prices, stock_y, stock_x, alpha=ALPHA)
        ar1 = diag["ar1"]
        lb = diag["ljung_box"]

        pair_label = f"{stock_y} - {diag['hedge_ratio']:.2f}*{stock_x}"
        y_clean = stock_y.replace(".NS", "")
        x_clean = stock_x.replace(".NS", "")
        plot_path = PLOTS_DIR / f"arima_diag_{y_clean}_{x_clean}.png"
        plot_spread_diagnostics(
            spread=diag["spread"],
            ar1_res=ar1,
            lb_df=lb,
            pair_title=pair_label,
            save_path=plot_path,
            lags=args.lags,
        )
        saved_plots.append(plot_path)

        lb5_p = float(lb.loc[5, "lb_pvalue"])
        lb10_p = float(lb.loc[10, "lb_pvalue"])
        lb20_p = float(lb.loc[20, "lb_pvalue"])
        white_noise_pass = bool(lb["is_white_noise"].all())

        summary_rows.append(
            {
                "Stock_Y": stock_y,
                "Stock_X": stock_x,
                "hedge_ratio": diag["hedge_ratio"],
                "phi1": ar1["phi1"],
                "theta_exact": ar1["theta_exact"],
                "half_life_ar1": ar1["half_life_ar1"],
                "half_life_euler": ar1["half_life_euler"],
                "resid_sigma": ar1["sigma"],
                "aic": ar1["aic"],
                "lb_p_lag5": lb5_p,
                "lb_p_lag10": lb10_p,
                "lb_p_lag20": lb20_p,
                "white_noise": "PASS" if white_noise_pass else "FAIL",
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_PATH, index=False)

    print("\n=== AR(1) Mean-Reversion & Ljung-Box Residual Diagnostics ===")
    print(
        summary_df.to_string(
            index=False,
            float_format=lambda v: f"{v:.4f}",
        )
    )

    print("\nSaved outputs:")
    print(f"  - Summary CSV : {SUMMARY_PATH}")
    for path in saved_plots:
        print(f"  - Plot        : {path}")


if __name__ == "__main__":
    main()