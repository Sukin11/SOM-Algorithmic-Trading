"""
run_benchmark.py
----------------
Load the frozen original SPY historical price series, fit the existing SOM
trading pipeline, and compare SOM against Buy-and-Hold, Moving Average, and Cash.
Only the strategy comparison is produced; no baseline reference workbook is needed.

Run this file from the root of the SOM project:
    python run_benchmark.py

This reproduction mode deliberately does not download fresh Yahoo Finance data.
It uses the exact 2,514-observation SPY adjusted-close series from the original
baseline experiment (12 Dec 2016 to 11 Dec 2026).
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from som_algo_trading import SOMTradingPipeline, TradingConfig
from som_algo_trading.backtesting import ExecutionConfig
from som_algo_trading.portfolio import PortfolioConfig
from som_algo_trading.evaluation import EvaluationConfig
from som_algo_trading.benchmark import BenchmarkConfig


# ---------------------------------------------------------------------
# 1. Experiment settings
# ---------------------------------------------------------------------

TICKER = "SPY"
PERIOD = "FROZEN_BASELINE"
INTERVAL = "1d"
DATA_PATH = Path(__file__).resolve().parent / "data" / "SPY_original_baseline_prices.csv"
EXPECTED_DATA_SHA256 = "07777605008fcf754b8fe301b551b4b215e5b78784b490fd8673b0db12daccaa"
EXPECTED_OBSERVATIONS = 2514

# SOM settings. These are the project's existing default-style settings,
# made explicit so the experiment is reproducible.
TRADING_CONFIG = TradingConfig(
    window_size=30,
    grid_rows=10,
    grid_cols=10,
    num_iterations=10_000,
    min_cluster_samples=30,
    train_ratio=0.80,
    random_state=42,
)

# Use the same execution and portfolio assumptions for SOM and executable
# benchmark strategies. Costs are assumptions, not observed broker fees.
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

BENCHMARK_CONFIG = BenchmarkConfig(
    short_window=20,
    long_window=50,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "benchmark_outputs"


# ---------------------------------------------------------------------
# 2. Load and validate the frozen original SPY data
# ---------------------------------------------------------------------

def download_adjusted_close(
    ticker: str = TICKER,
    period: str = PERIOD,
    interval: str = INTERVAL,
) -> pd.Series:
    """Load the exact frozen SPY adjusted-close series used in the original baseline.

    The function name is retained for compatibility with the original runner.
    No network request or fresh Yahoo Finance download is performed.
    """

    if ticker != "SPY":
        raise ValueError(
            "The frozen baseline file is specifically for SPY. "
            "Use a separate data file and runner for another instrument."
        )

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Frozen SPY data not found: {DATA_PATH}\\n"
            "Place SPY_original_baseline_prices.csv in the project's data/ folder."
        )

    import hashlib

    actual_sha256 = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    if actual_sha256 != EXPECTED_DATA_SHA256:
        raise ValueError(
            "Frozen SPY dataset checksum mismatch. The file may have been "
            "edited or replaced.\\n"
            f"Expected: {EXPECTED_DATA_SHA256}\\n"
            f"Received: {actual_sha256}"
        )

    print("Loading frozen original SPY data (no Yahoo Finance download)...")
    data = pd.read_csv(DATA_PATH, parse_dates=["Date"])

    required = {"Date", "Adjusted Close"}
    if not required.issubset(data.columns):
        raise ValueError(
            f"Frozen data must contain columns {sorted(required)}. "
            f"Found: {data.columns.tolist()}"
        )

    data = data.loc[:, ["Date", "Adjusted Close"]].dropna()
    data = data.sort_values("Date").reset_index(drop=True)

    if data["Date"].duplicated().any():
        raise ValueError("Frozen SPY data contains duplicate dates.")

    close = pd.Series(
        data["Adjusted Close"].to_numpy(dtype=float),
        index=pd.DatetimeIndex(data["Date"]),
        name="adjusted_close",
    )
    close = close.replace([np.inf, -np.inf], np.nan).dropna()
    close = close[close > 0.0]

    if len(close) != EXPECTED_OBSERVATIONS:
        raise ValueError(
            f"Expected {EXPECTED_OBSERVATIONS:,} frozen observations, "
            f"but found {len(close):,}."
        )

    if close.index[0].date().isoformat() != "2016-12-12":
        raise ValueError("Unexpected first date in frozen SPY dataset.")
    if close.index[-1].date().isoformat() != "2026-12-11":
        raise ValueError("Unexpected last date in frozen SPY dataset.")

    print(
        f"Verified {len(close):,} observations "
        f"from {close.index[0].date()} to {close.index[-1].date()}."
    )
    print(f"Dataset SHA-256: {actual_sha256}")
    return close


# ---------------------------------------------------------------------
# 3. Fit SOM and run the strategy comparison
# ---------------------------------------------------------------------

def main() -> None:
    try:
        close_prices = download_adjusted_close()
    except Exception as exc:
        print(f"\nDATA DOWNLOAD ERROR: {exc}")
        sys.exit(1)

    prices = close_prices.to_numpy(dtype=float)

    if prices.ndim != 1 or not np.all(np.isfinite(prices)):
        raise ValueError("The price input must be a finite one-dimensional array.")

    print("\nInitialising SOM trading pipeline...")
    pipeline = SOMTradingPipeline(config=TRADING_CONFIG)

    print("Fitting SOM pipeline on the chronological price series...")
    pipeline.fit(prices)

    print("\nRunning SOM / benchmark strategy comparison...")
    comparison = pipeline.compare_strategies(
        benchmark_config=BENCHMARK_CONFIG,
        execution_config=EXECUTION_CONFIG,
        portfolio_config=PORTFOLIO_CONFIG,
        evaluation_config=EVALUATION_CONFIG,
    )

    # comparison.summary is a dictionary keyed by strategy name.
    summary = pd.DataFrame.from_dict(comparison.summary, orient="index")
    summary.index.name = "strategy"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save the unrounded numeric metrics for later analysis.
    file_stem = f"{TICKER.replace('^', '')}_strategy_comparison"
    summary_path = OUTPUT_DIR / f"{file_stem}.csv"
    excel_path = OUTPUT_DIR / f"{file_stem}.xlsx"
    summary.to_csv(summary_path, float_format="%.10f")

    # Create a companion Excel workbook. Keep the strategy metrics numeric
    # (rather than converting them to formatted strings) so they can be
    # sorted, charted, and used in further calculations in Excel.
    experiment_details = pd.DataFrame(
        {
            "Setting": [
                "Ticker",
                "Price field",
                "Data source",
                "Data mode",
                "Period",
                "Interval",
                "Observations", 
                "Dataset SHA-256",
                "Sample start",
                "Sample end",
                "Training ratio",
                "SOM window size",
                "SOM grid",
                "SOM iterations",
                "Minimum cluster samples",
                "Moving-average rule",
                "Transaction cost (bps)",
                "Slippage (bps)",
                "Total assumed cost (bps)",
                "Allow short positions",
                "Initial capital",
                "Holdout design",
            ],
            "Value": [
                TICKER,
                "Auto-adjusted Close",
                "Frozen original baseline CSV",
                "Fixed historical dataset; no network download",
                PERIOD,
                INTERVAL,
                len(close_prices),
                EXPECTED_DATA_SHA256,
                str(close_prices.index[0].date()),
                str(close_prices.index[-1].date()),
                TRADING_CONFIG.train_ratio,
                TRADING_CONFIG.window_size,
                f"{TRADING_CONFIG.grid_rows} x {TRADING_CONFIG.grid_cols}",
                TRADING_CONFIG.num_iterations,
                TRADING_CONFIG.min_cluster_samples,
                (
                    f"{BENCHMARK_CONFIG.short_window}-day / "
                    f"{BENCHMARK_CONFIG.long_window}-day SMA"
                ),
                EXECUTION_CONFIG.transaction_cost_bps,
                EXECUTION_CONFIG.slippage_bps,
                (
                    EXECUTION_CONFIG.transaction_cost_bps
                    + EXECUTION_CONFIG.slippage_bps
                ),
                EXECUTION_CONFIG.allow_short,
                EXECUTION_CONFIG.initial_capital,
                "Fixed chronological holdout; no walk-forward retraining",
            ],
        }
    )

    price_history = close_prices.rename("Adjusted Close").to_frame()
    price_history.index.name = "Date"

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Strategy Comparison")
        experiment_details.to_excel(
            writer, sheet_name="Experiment Details", index=False
        )
        price_history.to_excel(writer, sheet_name="Price History")

        # Apply practical formatting to each worksheet.
        workbook = writer.book

        comparison_sheet = writer.sheets["Strategy Comparison"]
        comparison_sheet.freeze_panes = "B2"
        comparison_sheet.auto_filter.ref = comparison_sheet.dimensions
        comparison_sheet.column_dimensions["A"].width = 24
        for column_cells in comparison_sheet.columns:
            column_letter = column_cells[0].column_letter
            if column_letter != "A":
                comparison_sheet.column_dimensions[column_letter].width = 18
                for cell in column_cells[1:]:
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = "0.0000"

        details_sheet = writer.sheets["Experiment Details"]
        details_sheet.freeze_panes = "A2"
        details_sheet.auto_filter.ref = details_sheet.dimensions
        details_sheet.column_dimensions["A"].width = 32
        details_sheet.column_dimensions["B"].width = 58

        prices_sheet = writer.sheets["Price History"]
        prices_sheet.freeze_panes = "B2"
        prices_sheet.auto_filter.ref = prices_sheet.dimensions
        prices_sheet.column_dimensions["A"].width = 16
        prices_sheet.column_dimensions["B"].width = 20
        for cell in prices_sheet["B"][1:]:
            cell.number_format = "#,##0.0000"

    print("\n" + "=" * 88)
    print(f"STRATEGY COMPARISON: {TICKER}")
    print("=" * 88)
    print(summary.to_string(float_format=lambda value: f"{value:,.4f}"))
    print("=" * 88)

    print("\nExperiment details")
    print(f"Ticker:                 {TICKER}")
    print(f"Price field:            frozen adjusted Close")
    print(f"Data source:            {DATA_PATH}")
    print(f"Observations:           {len(close_prices):>8,}")
    print(f"Dataset SHA-256:        {EXPECTED_DATA_SHA256}")
    print(f"Sample start:           {close_prices.index[0].date()}")
    print(f"Sample end:             {close_prices.index[-1].date()}")
    print(f"Training ratio:         {TRADING_CONFIG.train_ratio:.0%}")
    print(f"SOM window size:        {TRADING_CONFIG.window_size}")
    print(
        "Moving-average rule:   "
        f"{BENCHMARK_CONFIG.short_window}-day / "
        f"{BENCHMARK_CONFIG.long_window}-day SMA"
    )
    print(
        "Assumed execution cost: "
        f"{EXECUTION_CONFIG.transaction_cost_bps + EXECUTION_CONFIG.slippage_bps:.1f} "
        "bps per unit turnover"
    )
    print(f"Initial capital:        {EXECUTION_CONFIG.initial_capital:,.2f}")
    print(f"\nSaved CSV comparison to:\n{summary_path}")
    print(f"Saved Excel workbook to:\n{excel_path}")
    print("Excel sheets: Strategy Comparison, Experiment Details, and Price History.")

    print(
        "\nReminder: this is a fixed chronological holdout comparison, "
        "not walk-forward retraining. This run uses the frozen original SPY "
        "price series and does not download fresh Yahoo Finance data. "
        "The transaction-cost and slippage inputs are illustrative assumptions."
    )


if __name__ == "__main__":
    main()
