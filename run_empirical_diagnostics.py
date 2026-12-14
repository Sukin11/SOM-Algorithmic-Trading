"""Reconstruct daily diagnostics for the existing SPY SOM baseline.

This script does not alter strategy parameters or the production package.
It re-fits the existing deterministic pipeline with the baseline settings,
reuses the existing execution/portfolio/benchmark engines, checks the
reconstructed summary against the saved baseline workbook, and exports daily
signal, position, return, equity, and drawdown diagnostics.

Run from the project root:
    python run_empirical_diagnostics.py

Input:
    benchmark_outputs/SPY_strategy_comparison.xlsx

Output:
    benchmark_outputs/SPY_empirical_diagnostics.xlsx
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from som_algo_trading import SOMTradingPipeline, TradingConfig
from som_algo_trading.backtesting import ExecutionConfig
from som_algo_trading.portfolio import PortfolioConfig
from som_algo_trading.evaluation import EvaluationConfig
from som_algo_trading.benchmark import BenchmarkConfig


ROOT = Path(__file__).resolve().parent
INPUT_XLSX = ROOT / "benchmark_outputs" / "SPY_strategy_comparison.xlsx"
OUTPUT_XLSX = ROOT / "benchmark_outputs" / "SPY_empirical_diagnostics.xlsx"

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


def _signal_summary(signals: pd.Series, actual: np.ndarray, halted: np.ndarray) -> pd.DataFrame:
    counts = signals.value_counts().reindex(["BUY", "SELL", "HOLD"], fill_value=0)
    n = len(signals)
    buy = signals.eq("BUY").to_numpy()
    sell = signals.eq("SELL").to_numpy()
    directional_n = int(buy.sum() + sell.sum())
    rows = [
        ("Test observations", n),
        ("BUY signals", int(buy.sum())),
        ("SELL signals", int(sell.sum())),
        ("HOLD signals", int(counts["HOLD"])),
        ("Anomaly-halted observations (subset of HOLD)", int(halted.sum())),
        ("Directional signal coverage", directional_n / n if n else np.nan),
        ("BUY win rate", float(np.mean(actual[buy] > 0)) if buy.any() else np.nan),
        ("SELL directional accuracy", float(np.mean(actual[sell] < 0)) if sell.any() else np.nan),
        ("Combined directional accuracy", float((np.sum(actual[buy] > 0) + np.sum(actual[sell] < 0)) / directional_n) if directional_n else np.nan),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Value"])


def _position_summary(position: np.ndarray, turnover: np.ndarray, n_trades: int) -> pd.DataFrame:
    p = np.asarray(position, dtype=float)
    previous = np.r_[0.0, p[:-1]]
    entries = (previous == 0.0) & (p != 0.0)
    exits = (previous != 0.0) & (p == 0.0)
    reversals = (previous * p) < 0.0
    rows = [
        ("Long exposure periods", int(np.sum(p > 0))),
        ("Short exposure periods", int(np.sum(p < 0))),
        ("Cash periods", int(np.sum(p == 0))),
        ("Long exposure share", float(np.mean(p > 0))),
        ("Short exposure share", float(np.mean(p < 0))),
        ("Cash exposure share", float(np.mean(p == 0))),
        ("Average signed position", float(np.mean(p))),
        ("Average absolute exposure", float(np.mean(np.abs(p)))),
        ("Position entries", int(entries.sum())),
        ("Position exits", int(exits.sum())),
        ("Position reversals", int(reversals.sum())),
        ("Continuous trade episodes (evaluator definition)", int(n_trades)),
        ("Total turnover", float(np.sum(turnover))),
        ("Mean daily turnover", float(np.mean(turnover))),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Value"])


def main() -> None:
    if not INPUT_XLSX.exists():
        raise FileNotFoundError(f"Baseline workbook not found: {INPUT_XLSX}")

    price_df = pd.read_excel(INPUT_XLSX, sheet_name="Price History", parse_dates=["Date"])
    required = {"Date", "Adjusted Close"}
    if not required.issubset(price_df.columns):
        raise ValueError(f"Price History must contain columns {sorted(required)}")
    price_df = price_df.loc[:, ["Date", "Adjusted Close"]].dropna().sort_values("Date").reset_index(drop=True)
    dates = pd.to_datetime(price_df["Date"]).to_numpy()
    prices = price_df["Adjusted Close"].to_numpy(dtype=float)
    if len(prices) < 300 or not np.all(np.isfinite(prices)) or np.any(prices <= 0):
        raise ValueError("Price history is invalid or too short for the baseline experiment.")

    print(f"Loaded {len(prices):,} SPY observations: {pd.Timestamp(dates[0]).date()} to {pd.Timestamp(dates[-1]).date()}")
    print("Fitting the existing SOM pipeline with unchanged baseline configuration...")
    pipeline = SOMTradingPipeline(config=TRADING_CONFIG).fit(prices)

    print("Reusing the existing strategy comparison and accounting engines...")
    comparison = pipeline.compare_strategies(
        benchmark_config=BENCHMARK_CONFIG,
        execution_config=EXECUTION_CONFIG,
        portfolio_config=PORTFOLIO_CONFIG,
        evaluation_config=EVALUATION_CONFIG,
    )
    # This returns the authoritative ForecastResult sequence used by the
    # pipeline's fixed-holdout signal-generation method.
    diagnostics = pipeline.backtest()
    forecasts = diagnostics["signals"]
    som_bt = comparison.strategies["som"].backtest_result
    n = len(som_bt.net_returns)

    decision_indices = np.asarray(pipeline._test_decision_indices, dtype=int)
    if len(decision_indices) != n:
        raise RuntimeError("Decision dates do not align with the SOM backtest periods.")
    decision_dates = pd.to_datetime(dates[decision_indices])
    return_dates = pd.to_datetime(dates[decision_indices + 1])
    actual_returns = np.asarray(pipeline.y_test, dtype=float)

    # Recover raw BMU and quantisation error for every test observation.
    raw_bmus = [pipeline.som_core.get_bmu(vec) for vec in pipeline.X_test]
    qes = np.asarray([pipeline.som_core.quantization_error(vec) for vec in pipeline.X_test], dtype=float)
    halted = qes > float(pipeline.live_inference.anomaly_threshold)

    signal_rows = []
    for i, forecast in enumerate(forecasts):
        raw_bmu = raw_bmus[i]
        signal_rows.append({
            "Decision Date": decision_dates[i],
            "Return Date": return_dates[i],
            "Actual Forward Return": actual_returns[i],
            "SOM Signal": forecast.signal,
            "Raw BMU Row": int(raw_bmu[0]),
            "Raw BMU Column": int(raw_bmu[1]),
            "Quantisation Error": qes[i],
            "Anomaly Threshold": float(pipeline.live_inference.anomaly_threshold),
            "Anomaly Halt": bool(halted[i]),
            "Conditional Mean Return": forecast.expected_return,
            "Conditional Median Return": forecast.median_return,
            "Historical Win Rate": forecast.win_rate,
            "Historical Cluster Matches": int(forecast.n_matches),
            "Signal Reason": forecast.reason,
        })
    daily_signals = pd.DataFrame(signal_rows)

    # All strategy outputs below are read directly from the project's own
    # BacktestResult and PortfolioResult objects.
    positions = pd.DataFrame({"Decision Date": decision_dates, "Return Date": return_dates})
    returns = pd.DataFrame({
        "Decision Date": decision_dates,
        "Return Date": return_dates,
        "Underlying Asset Return": som_bt.asset_returns,
    })
    equity = pd.DataFrame({"Date": np.r_[decision_dates[:1], return_dates]})
    drawdowns = pd.DataFrame({"Date": return_dates})

    for name, run in comparison.strategies.items():
        bt = run.backtest_result
        portfolio = run.portfolio_result
        positions[f"{name} Signal"] = comparison.signals[name]
        positions[f"{name} Position"] = bt.positions
        positions[f"{name} Turnover"] = bt.turnover
        returns[f"{name} Gross Return"] = bt.gross_returns
        returns[f"{name} Transaction Cost (return fraction)"] = bt.transaction_costs
        returns[f"{name} Transaction Cost ($)"] = portfolio.transaction_cost_amounts
        returns[f"{name} Net Return"] = bt.net_returns
        equity[name] = portfolio.equity_curve
        drawdowns[name] = portfolio.drawdown_curve[1:]

    som_eval = comparison.strategies["som"].evaluation_result
    signal_summary = _signal_summary(
        pd.Series([f.signal for f in forecasts]), actual_returns, halted
    )
    position_summary = _position_summary(
        som_bt.positions, som_bt.turnover,
        som_eval.trading_metrics.get("n_trades", 0),
    )

    # Baseline reconciliation: compare key reconstructed values with the
    # saved baseline workbook. Differences are reported, never silently hidden.
    saved_summary = pd.read_excel(INPUT_XLSX, sheet_name="Strategy Comparison").set_index("strategy")
    reconstructed_summary = pd.DataFrame.from_dict(comparison.summary, orient="index")
    compare_fields = ["total_return", "cagr", "sharpe_ratio", "max_drawdown", "total_turnover", "n_trades", "exposure", "final_equity"]
    reconciliation_rows = []
    for strategy in reconstructed_summary.index:
        for field in compare_fields:
            saved = float(saved_summary.loc[strategy, field]) if strategy in saved_summary.index and field in saved_summary else np.nan
            current = float(reconstructed_summary.loc[strategy, field])
            reconciliation_rows.append({
                "Strategy": strategy,
                "Metric": field,
                "Saved Baseline": saved,
                "Reconstructed": current,
                "Difference": current - saved if np.isfinite(saved) else np.nan,
                "Absolute Difference": abs(current - saved) if np.isfinite(saved) else np.nan,
            })
    reconciliation = pd.DataFrame(reconciliation_rows)

    # Preserve the original three workbook sheets and append diagnostics.
    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        for sheet in ["Strategy Comparison", "Experiment Details", "Price History"]:
            original = pd.read_excel(INPUT_XLSX, sheet_name=sheet)
            original.to_excel(writer, sheet_name=sheet, index=False)
        reconstructed_summary.reset_index(names="strategy").to_excel(writer, sheet_name="Reconstructed Summary", index=False)
        reconciliation.to_excel(writer, sheet_name="Baseline Reconciliation", index=False)
        daily_signals.to_excel(writer, sheet_name="Daily SOM Signals", index=False)
        positions.to_excel(writer, sheet_name="Daily Positions", index=False)
        returns.to_excel(writer, sheet_name="Daily Returns", index=False)
        equity.to_excel(writer, sheet_name="Equity Curves", index=False)
        drawdowns.to_excel(writer, sheet_name="Drawdown Analysis", index=False)
        signal_summary.to_excel(writer, sheet_name="Signal Summary", index=False)
        position_summary.to_excel(writer, sheet_name="Position Summary", index=False)

        # Apply readable date/number formats without altering stored values.
        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for col_cells in ws.columns:
                max_len = max((len(str(c.value)) if c.value is not None else 0) for c in col_cells[:200])
                ws.column_dimensions[col_cells[0].column_letter].width = min(max(max_len + 2, 12), 42)

    print(f"\nSaved diagnostics workbook: {OUTPUT_XLSX}")
    print("\nReconstructed strategy summary:")
    print(reconstructed_summary[compare_fields].to_string())
    print("\nSOM signal summary:")
    print(signal_summary.to_string(index=False))
    print("\nSOM position summary:")
    print(position_summary.to_string(index=False))
    print("\nBaseline reconciliation (largest absolute differences):")
    print(reconciliation.sort_values("Absolute Difference", ascending=False).head(12).to_string(index=False))
    print("\nNote: a changed SOM summary versus the saved workbook must be investigated before interpreting the daily diagnostics.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nDIAGNOSTICS ERROR: {exc}", file=sys.stderr)
        raise
