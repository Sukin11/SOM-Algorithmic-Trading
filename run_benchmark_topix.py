"""\
TOPIX ETF (1306.T) SOM benchmark experiment.

Run from the SOM project root:
    python run_benchmark_topix.py

First run downloads Yahoo Finance data, validates it, and freezes the adjusted
price series under data/. Later runs reuse that frozen file by default.
Use --refresh-data to deliberately download and replace the frozen series.

The existing SOM package, configuration, execution engine, portfolio engine,
and benchmark definitions are reused without modification.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from som_algo_trading import SOMTradingPipeline, TradingConfig
from som_algo_trading.backtesting import ExecutionConfig
from som_algo_trading.portfolio import PortfolioConfig
from som_algo_trading.evaluation import EvaluationConfig
from som_algo_trading.benchmark import BenchmarkConfig


# ---------------------------------------------------------------------
# 1. Experiment settings (kept identical to the SPY baseline)
# ---------------------------------------------------------------------
TICKER = "1306.T"
PERIOD = "10y"
INTERVAL = "1d"
MIN_OBSERVATIONS = 1_500
EXTREME_RETURN_THRESHOLD = 0.15  # flag only; do not silently remove observations

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "benchmark_outputs"
FROZEN_DATA_PATH = DATA_DIR / "TOPIX_1306_adjusted_close.csv"

TRADING_CONFIG = TradingConfig(
    window_size=30,
    grid_rows=10,
    grid_cols=10,
    num_iterations=10_000,
    min_cluster_samples=30,
    train_ratio=0.80,
    random_state=42,
)
EXECUTION_CONFIG = ExecutionConfig(
    initial_capital=100_000.0,
    position_size=1.0,
    transaction_cost_bps=5.0,
    slippage_bps=5.0,
    allow_short=True,
    liquidate_at_end=False,
)
PORTFOLIO_CONFIG = PortfolioConfig(
    initial_capital=100_000.0,
    periods_per_year=252,
    annual_risk_free_rate=0.0,
)
EVALUATION_CONFIG = EvaluationConfig(
    periods_per_year=252,
    annual_risk_free_rate=0.0,
)
BENCHMARK_CONFIG = BenchmarkConfig(short_window=20, long_window=50)


def _select_field(data: pd.DataFrame, field: str, ticker: str = TICKER) -> pd.Series:
    """Select one field from either flat or yfinance MultiIndex columns."""
    if isinstance(data.columns, pd.MultiIndex):
        matches = [c for c in data.columns if field in tuple(map(str, c))]
        ticker_matches = [c for c in matches if ticker in tuple(map(str, c))]
        matches = ticker_matches or matches
        if not matches:
            raise KeyError(f"Could not find {field!r}; columns={data.columns.tolist()}")
        values = data.loc[:, matches[0]]
    else:
        if field not in data.columns:
            raise KeyError(f"Could not find {field!r}; columns={data.columns.tolist()}")
        values = data[field]
    if isinstance(values, pd.DataFrame):
        if values.shape[1] != 1:
            raise ValueError(f"Expected one {field} series, got {values.shape[1]} columns")
        values = values.iloc[:, 0]
    return values


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_and_freeze() -> tuple[pd.Series, pd.DataFrame, str]:
    print(f"Downloading {TICKER} from Yahoo Finance ({PERIOD}, {INTERVAL})...")
    raw = yf.download(
        TICKER,
        period=PERIOD,
        interval=INTERVAL,
        auto_adjust=False,
        actions=True,
        progress=False,
        threads=False,
    )
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned no data. Check ticker/network availability.")

    # Use Adj Close: adjusted for distributions and splits. Raw Close is retained
    # for audit only; it is not passed to the SOM.
    adjusted = _select_field(raw, "Adj Close").astype(float).rename("adjusted_close")
    raw_close = _select_field(raw, "Close").astype(float).rename("raw_close")
    volume = _select_field(raw, "Volume").astype(float).rename("volume")

    audit = pd.concat([adjusted, raw_close, volume], axis=1).sort_index()
    for field in ("Dividends", "Stock Splits"):
        try:
            audit[field.lower().replace(" ", "_")] = _select_field(raw, field).astype(float)
        except KeyError:
            audit[field.lower().replace(" ", "_")] = 0.0

    # Validate index and raw fields before creating the frozen model input.
    audit.index = pd.to_datetime(audit.index)
    if audit.index.tz is not None:
        audit.index = audit.index.tz_localize(None)
    audit = audit.sort_index()
    if audit.index.has_duplicates:
        dupes = int(audit.index.duplicated(keep=False).sum())
        raise ValueError(f"Duplicate trading dates detected ({dupes} rows); refusing to continue.")
    if audit["adjusted_close"].isna().any() or audit["raw_close"].isna().any():
        raise ValueError("Missing adjusted/raw closing prices detected; refusing silent imputation.")
    if (audit[["adjusted_close", "raw_close"]] <= 0).any().any():
        raise ValueError("Non-positive prices detected; refusing to continue.")
    if (audit["volume"] < 0).any():
        raise ValueError("Negative trading volume detected.")
    if len(audit) < MIN_OBSERVATIONS:
        raise ValueError(f"Only {len(audit):,} observations; expected at least {MIN_OBSERVATIONS:,}.")

    adjusted = audit["adjusted_close"].copy()
    adjusted.index.name = "Date"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    adjusted.to_frame().to_csv(FROZEN_DATA_PATH, float_format="%.12f", date_format="%Y-%m-%d")
    digest = sha256_file(FROZEN_DATA_PATH)
    print(f"Downloaded and froze {len(adjusted):,} observations: {adjusted.index[0].date()} to {adjusted.index[-1].date()}")
    print(f"Frozen data: {FROZEN_DATA_PATH}")
    print(f"Dataset SHA-256: {digest}")
    return adjusted, audit, digest


def load_frozen() -> tuple[pd.Series, pd.DataFrame, str]:
    if not FROZEN_DATA_PATH.exists():
        raise FileNotFoundError(f"Frozen data not found: {FROZEN_DATA_PATH}")
    frame = pd.read_csv(FROZEN_DATA_PATH, parse_dates=["Date"], index_col="Date")
    if "adjusted_close" not in frame.columns:
        raise ValueError("Frozen CSV must contain an 'adjusted_close' column.")
    prices = frame["adjusted_close"].astype(float).sort_index()
    if prices.index.has_duplicates or prices.isna().any() or (prices <= 0).any():
        raise ValueError("Frozen price file failed date/price validation.")
    if len(prices) < MIN_OBSERVATIONS:
        raise ValueError(f"Frozen dataset has only {len(prices):,} observations.")
    digest = sha256_file(FROZEN_DATA_PATH)
    audit = pd.DataFrame({"adjusted_close": prices})
    print(f"Loaded frozen data: {len(prices):,} observations, {prices.index[0].date()} to {prices.index[-1].date()}")
    print(f"Dataset SHA-256: {digest}")
    return prices, audit, digest


def build_data_quality(prices: pd.Series, audit: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    returns = prices.pct_change().dropna()
    extreme = returns[returns.abs() >= EXTREME_RETURN_THRESHOLD]
    q = pd.DataFrame([
        ("Ticker", TICKER),
        ("Observations", len(prices)),
        ("Start date", str(prices.index.min().date())),
        ("End date", str(prices.index.max().date())),
        ("Duplicate dates", int(prices.index.has_duplicates)),
        ("Missing adjusted prices", int(prices.isna().sum())),
        ("Non-positive prices", int((prices <= 0).sum())),
        ("Return observations", len(returns)),
        ("Mean daily return", float(returns.mean())),
        ("Daily return volatility", float(returns.std(ddof=1))),
        ("Minimum daily return", float(returns.min())),
        ("Maximum daily return", float(returns.max())),
        ("Absolute daily returns >= 15%", len(extreme)),
        ("Zero-volume observations (if available)", int((audit["volume"] == 0).sum()) if "volume" in audit else np.nan),
        ("Data policy", "Adjusted Close; extreme returns flagged for review, not automatically removed"),
    ], columns=["Check", "Value"])
    extremes = pd.DataFrame({"daily_return": extreme})
    extremes.index.name = "Date"
    return q, extremes


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the 1306.T TOPIX ETF SOM benchmark experiment.")
    parser.add_argument("--refresh-data", action="store_true", help="Download and replace the frozen 1306.T dataset.")
    args = parser.parse_args()

    try:
        if args.refresh_data or not FROZEN_DATA_PATH.exists():
            prices, audit, digest = download_and_freeze()
        else:
            prices, audit, digest = load_frozen()
    except Exception as exc:
        print(f"\nDATA ERROR: {exc}")
        sys.exit(1)

    quality, extremes = build_data_quality(prices, audit)
    print("\nDATA QUALITY SUMMARY")
    print(quality.to_string(index=False))
    if not extremes.empty:
        print("\nWARNING: Extreme daily returns (absolute return >= 15%) require review:")
        print(extremes.to_string())
        print("These observations are retained; inspect corporate actions/data quality before interpreting results.")

    values = prices.to_numpy(dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("SOM input must be a finite one-dimensional price series.")

    print("\nInitialising existing SOM trading pipeline...")
    pipeline = SOMTradingPipeline(config=TRADING_CONFIG)
    print("Fitting SOM pipeline on the chronological 80:20 sample...")
    pipeline.fit(values)
    print("Running SOM / Buy-and-Hold / Moving Average / Cash comparison...")
    comparison = pipeline.compare_strategies(
        benchmark_config=BENCHMARK_CONFIG,
        execution_config=EXECUTION_CONFIG,
        portfolio_config=PORTFOLIO_CONFIG,
        evaluation_config=EVALUATION_CONFIG,
    )

    summary = pd.DataFrame.from_dict(comparison.summary, orient="index")
    summary.index.name = "strategy"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "TOPIX_1306_strategy_comparison.csv"
    xlsx_path = OUTPUT_DIR / "TOPIX_1306_strategy_comparison.xlsx"
    summary.to_csv(csv_path, float_format="%.10f")

    details = pd.DataFrame({"Setting": [
        "Instrument", "Ticker", "Underlying benchmark", "Currency", "Price field",
        "Download period", "Interval", "Observations", "Sample start", "Sample end",
        "Dataset SHA-256", "Training ratio", "Window size", "SOM grid", "SOM iterations",
        "Minimum cluster samples", "Random seed", "Moving average", "Transaction cost (bps)",
        "Slippage (bps)", "Allow short positions", "Initial capital", "Annualisation",
        "Risk-free rate", "Holdout design",
    ], "Value": [
        "NEXT FUNDS TOPIX Exchange Traded Fund", TICKER, "TOPIX-linked ETF exposure", "JPY",
        "Yahoo Finance Adj Close (distribution/split adjusted)", PERIOD, INTERVAL, len(prices),
        str(prices.index[0].date()), str(prices.index[-1].date()), digest,
        TRADING_CONFIG.train_ratio, TRADING_CONFIG.window_size,
        f"{TRADING_CONFIG.grid_rows} x {TRADING_CONFIG.grid_cols}", TRADING_CONFIG.num_iterations,
        TRADING_CONFIG.min_cluster_samples, TRADING_CONFIG.random_state,
        "20-day / 50-day SMA", EXECUTION_CONFIG.transaction_cost_bps,
        EXECUTION_CONFIG.slippage_bps, EXECUTION_CONFIG.allow_short,
        EXECUTION_CONFIG.initial_capital, PORTFOLIO_CONFIG.periods_per_year,
        PORTFOLIO_CONFIG.annual_risk_free_rate, "Fixed chronological holdout; no walk-forward retraining",
    ]})

    price_history = prices.rename("Adjusted Close").to_frame()
    price_history.index.name = "Date"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Strategy Comparison")
        details.to_excel(writer, sheet_name="Experiment Details", index=False)
        price_history.to_excel(writer, sheet_name="Price History")
        quality.to_excel(writer, sheet_name="Data Quality", index=False)
        extremes.to_excel(writer, sheet_name="Extreme Returns")
        for name in writer.sheets:
            ws = writer.sheets[name]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for col in ws.columns:
                letter = col[0].column_letter
                max_len = max((len(str(c.value)) for c in col if c.value is not None), default=10)
                ws.column_dimensions[letter].width = min(max(max_len + 2, 14), 48)

    print("\n" + "=" * 88)
    print(f"STRATEGY COMPARISON: {TICKER} (1306.T)")
    print("=" * 88)
    print(summary.to_string(float_format=lambda x: f"{x:,.4f}"))
    print("=" * 88)
    print(f"\nSaved comparison CSV: {csv_path}")
    print(f"Saved comparison workbook: {xlsx_path}")
    print(f"Frozen price data: {FROZEN_DATA_PATH}")
    print(f"Dataset SHA-256: {digest}")
    print("\nNote: this is a fixed chronological holdout, not walk-forward retraining.")
    print("Review the Data Quality and Extreme Returns sheets before interpreting performance.")


if __name__ == "__main__":
    main()
