"""Download one adjusted-price dataset from Yahoo Finance using yfinance.

Run from the SOM project root:
    python download_market_data.py

To use another asset, edit TICKER and (if needed) START_DATE, END_DATE,
DATA_DIR, or MIN_OBSERVATIONS in the USER SETTINGS section below.

The script creates exactly one CSV in DATA_DIR. For 1306.T it preserves the
filename expected by the existing TOPIX runner:
    data/TOPIX_1306_adjusted_close.csv
For other tickers it creates:
    data/<TICKER>_adjusted_close.csv

CSV schema: Date, adjusted_close
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

# ---------------------------------------------------------------------------
# USER SETTINGS — edit these values before running the downloader
# ---------------------------------------------------------------------------
TICKER = "1306.T"          # Examples: 1306.T, SPY, ^N225, AAPL
START_DATE = "2016-12-15"  # Inclusive; set to None to use Yahoo's full history
END_DATE = None            # Exclusive; None means through the latest available date
DATA_DIR = Path("data")   # Relative to the project root
MIN_OBSERVATIONS = 300


def safe_ticker_name(ticker: str) -> str:
    """Convert a Yahoo ticker into a filesystem-safe filename component."""
    value = ticker.strip().upper()
    value = value.replace("^", "")
    value = re.sub(r"[^A-Z0-9_-]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    if not value:
        raise ValueError("Ticker does not produce a valid filename.")
    return value


def output_path_for(ticker: str, data_dir: Path) -> Path:
    """Keep the established TOPIX filename; derive names for other tickers."""
    if ticker.strip().upper() == "1306.T":
        filename = "TOPIX_1306_adjusted_close.csv"
    else:
        filename = f"{safe_ticker_name(ticker)}_adjusted_close.csv"
    return data_dir / filename


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def flatten_yfinance_columns(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Handle yfinance flat or MultiIndex columns without guessing a ticker."""
    if not isinstance(raw.columns, pd.MultiIndex):
        return raw

    # yfinance has returned both (Price, Ticker) and (Ticker, Price) layouts.
    for level in range(raw.columns.nlevels):
        values = raw.columns.get_level_values(level).astype(str)
        if ticker in set(values):
            raw = raw.xs(ticker, axis=1, level=level, drop_level=True)
            break
    else:
        # A single-ticker download can sometimes retain a one-ticker level.
        unique_counts = [raw.columns.get_level_values(i).nunique()
                         for i in range(raw.columns.nlevels)]
        singleton_levels = [i for i, count in enumerate(unique_counts) if count == 1]
        if not singleton_levels:
            raise ValueError(
                f"Cannot identify the {ticker!r} columns in Yahoo's response: "
                f"{raw.columns.tolist()}"
            )
        raw.columns = raw.columns.droplevel(singleton_levels[-1])

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [" ".join(map(str, col)).strip() for col in raw.columns]
    return raw


def download_adjusted_prices(
    ticker: str,
    start_date: Optional[str],
    end_date: Optional[str],
    min_observations: int,
) -> pd.DataFrame:
    """Download and validate a single ticker; return Date/adjusted_close data."""
    kwargs = {
        "tickers": ticker,
        "interval": "1d",
        "auto_adjust": False,
        "actions": True,
        "progress": False,
        "threads": False,
        "group_by": "column",
    }
    if start_date:
        kwargs["start"] = start_date
    if end_date:
        kwargs["end"] = end_date

    print(f"Downloading {ticker} from Yahoo Finance via yfinance {yf.__version__}...")
    raw = yf.download(**kwargs)
    if raw is None or raw.empty:
        raise RuntimeError(
            f"Yahoo Finance returned no data for {ticker!r}. "
            "Check the ticker symbol, date range and internet connection."
        )

    raw = flatten_yfinance_columns(raw, ticker)
    if "Adj Close" not in raw.columns:
        raise KeyError(
            "Yahoo Finance did not return 'Adj Close'. "
            f"Available fields: {list(raw.columns)}. "
            "The script will not silently substitute unadjusted Close."
        )

    # Validate required fields when present; adjusted close is the model input.
    raw.index = pd.to_datetime(raw.index)
    if getattr(raw.index, "tz", None) is not None:
        raw.index = raw.index.tz_localize(None)
    raw = raw.sort_index()
    if raw.index.has_duplicates:
        duplicate_dates = raw.index[raw.index.duplicated()].unique()
        raise ValueError(f"Duplicate dates found: {list(duplicate_dates[:10])}")

    adjusted = pd.to_numeric(raw["Adj Close"], errors="coerce")
    if adjusted.isna().any():
        raise ValueError("Adjusted closing prices contain missing or non-numeric values.")
    if (~(adjusted > 0)).any():
        raise ValueError("Adjusted closing prices contain zero or negative values.")
    if len(adjusted) < min_observations:
        raise ValueError(
            f"Only {len(adjusted):,} observations were returned; the configured "
            f"minimum is {min_observations:,}. Adjust MIN_OBSERVATIONS or the date range."
        )

    result = adjusted.to_frame(name="adjusted_close")
    result.index.name = "Date"
    return result


def main() -> None:
    # All user customisation is done here, at the top of this file.
    ticker = TICKER.strip().upper()
    if not ticker:
        raise ValueError("TICKER cannot be empty. Edit USER SETTINGS at the top of the file.")
    if MIN_OBSERVATIONS < 2:
        raise ValueError("MIN_OBSERVATIONS must be at least 2.")

    output_file = output_path_for(ticker, DATA_DIR)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    prices = download_adjusted_prices(
        ticker=ticker,
        start_date=START_DATE,
        end_date=END_DATE,
        min_observations=MIN_OBSERVATIONS,
    )

    # Write only after validation succeeds. This script creates exactly one CSV.
    prices.to_csv(output_file, index_label="Date", float_format="%.10f")
    daily_returns = prices["adjusted_close"].pct_change().dropna()
    extreme = daily_returns[daily_returns.abs() >= 0.15]

    print("\nDOWNLOAD AND VALIDATION COMPLETE")
    print("-" * 64)
    print(f"Ticker       : {ticker}")
    print(f"Source       : Yahoo Finance via yfinance {yf.__version__}")
    print(f"Observations : {len(prices):,}")
    print(f"Date range   : {prices.index[0].date()} to {prices.index[-1].date()}")
    print("Saved files  : 1")
    print(f"Dataset      : {output_file}")
    print(f"SHA-256      : {sha256(output_file)}")

    if not extreme.empty:
        print(
            f"\nWARNING: {len(extreme)} daily adjusted returns have absolute "
            "value >= 15%. They are retained for review:"
        )
        print(extreme.to_string())

    if ticker != "1306.T":
        print(
            "\nNOTE: The downloaded CSV is named for this ticker. "
            "Your existing run_benchmark_topix.py is configured specifically "
            "for 1306.T and must be updated before using a different ticker."
        )
    print("\nThe output contains only Date and adjusted_close.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nDOWNLOAD FAILED: {exc}", file=sys.stderr)
        raise
