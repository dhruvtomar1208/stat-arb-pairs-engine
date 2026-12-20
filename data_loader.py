from pathlib import Path
import pandas as pd
import yfinance as yf

# Two NSE sector pairs: Banking (HDFC/ICICI) and IT (TCS/Infosys)
TICKERS = ["HDFCBANK.NS", "ICICIBANK.NS", "TCS.NS", "INFY.NS"]
OUTPUT_PATH = Path("data") / "nse_pairs_5y_close.csv"


def fetch_daily_closes(tickers: list[str], period: str = "5y") -> pd.DataFrame:
    """Download 5-year split/dividend-adjusted daily closing prices from Yahoo Finance."""
    raw = yf.download(
        tickers=tickers,
        period=period,
        interval="1d",
        auto_adjust=True,
        threads=False,      # Prevents Windows SQLite 'database is locked' errors
        progress=False,
    )

    if raw.empty:
        raise ValueError("No data returned from Yahoo Finance. Check tickers or internet connection.")

    closes = raw["Close"].copy()

    # Catch partial download failures before dropna() can wipe the whole table
    failed = [col for col in tickers if col not in closes.columns or closes[col].isna().all()]
    if failed:
        raise ValueError(f"Download failed for: {', '.join(failed)}. Try running again.")

    closes = closes[tickers].sort_index()
    closes = closes.ffill().dropna()
    closes.index.name = "Date"
    return closes


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"Downloading 5-year daily closes for: {', '.join(TICKERS)}...")
    prices = fetch_daily_closes(TICKERS, period="5y")

    prices.to_csv(OUTPUT_PATH)

    print(f"\nSaved {len(prices)} trading days to {OUTPUT_PATH}")
    print(f"Date range : {prices.index.min().date()} -> {prices.index.max().date()}")
    print(f"Missing NaN: {int(prices.isna().sum().sum())}")
    print("\nLast 5 rows:")
    print(prices.tail().round(2))


if __name__ == "__main__":
    main()   