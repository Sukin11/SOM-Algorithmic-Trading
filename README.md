# SOM Algorithmic Trading

A modular, research-oriented **Self-Organizing Map (SOM)** algorithmic trading framework. The package converts historical return windows into SOM market-pattern clusters, estimates cluster-conditional forward-return statistics, and generates **BUY / SELL / HOLD** signals for the next return period.

The project includes data engineering, SOM training and inference, anomaly gating, signal generation, target-weight backtesting, portfolio accounting, performance evaluation, and benchmark strategy comparison.

> **Project status:** The core SOM and baseline benchmarking workflow has been implemented and tested. The latest complete test result reported by the project author is **179 passed**. Further robustness work—including starting-date sensitivity, walk-forward evaluation, additional assets, and transaction-cost sensitivity—remains future work.

---

## Table of Contents

1. [How It Works](#how-it-works)
2. [Project Structure](#project-structure)
3. [Installation](#installation)
4. [Quick Start](#quick-start)
5. [Using Your Own Data](#using-your-own-data)
6. [Configuration Reference](#configuration-reference)
7. [Pipeline and Data Alignment](#pipeline-and-data-alignment)
8. [Backtesting and Portfolio Accounting](#backtesting-and-portfolio-accounting)
9. [Strategy Benchmarking](#strategy-benchmarking)
10. [Baseline SPY Experiment](#baseline-spy-experiment)
11. [Reproducing Daily Empirical Diagnostics](#reproducing-daily-empirical-diagnostics)
12. [Saving and Loading a Trained Pipeline](#saving-and-loading-a-trained-pipeline)
13. [Visualisations](#visualisations)
14. [Running the Tests](#running-the-tests)
15. [Current Scope and Future Work](#current-scope-and-future-work)
16. [Disclaimer](#disclaimer)

---

## How It Works

```text
Chronological Price Series
          |
          v
Phase 1 — Data Engineering
  - Calculate simple daily returns
  - Construct rolling return windows
  - Align each window with its subsequent-period return
  - Split chronologically and purge overlapping training targets
  - Fit StandardScaler on training windows only
          |
          v
Phase 2 — SOM Training and Clustering
  - Initialise and train MiniSom
  - Map training windows to Best Matching Units (BMUs)
  - Build a map of training observations by BMU
          |
          v
Phase 3 — Inference and Anomaly Gate
  - Scale an observation with the training-fitted scaler
  - Identify its BMU
  - Calculate quantisation error (QE)
  - Assign HOLD when QE exceeds the training-derived threshold
          |
          v
Phase 4 — Conditional Forecasting
  - Retrieve training forward returns associated with the BMU
  - Calculate conditional mean return and win rate
  - Apply minimum-cluster and signal thresholds
  - Generate BUY / SELL / HOLD
          |
          v
Backtesting and Evaluation
  - Convert signals into target portfolio weights
  - Apply execution costs and slippage
  - Calculate net portfolio returns and equity
  - Evaluate risk, trading behaviour, and benchmarks
```

### Window and forward-return alignment

Let the simple return series be \(r_t\), and let the configured window size be \(w\). The feature window and its target are:

\[
X_i = [r_i, r_{i+1}, \ldots, r_{i+w-1}], \qquad y_i = r_{i+w}.
\]

The target is the return immediately following the feature window. The signal generated for `X_i` is applied directly to its aligned `y_i` in the backtesting engine. **Do not shift the signal a second time.**

---

## Project Structure

```text 
som_algo_trading/
|
|-- som_algo_trading/                 # Main Python package
|   |-- __init__.py
|   |-- config.py                     # TradingConfig and validation
|   |-- data.py                       # Returns, windows, split, scaling
|   |-- som.py                        # SOM construction, training, BMUs
|   |-- inference.py                  # Inference and anomaly detection
|   |-- forecaster.py                 # Conditional statistics and signals
|   |-- pipeline.py                   # End-to-end orchestration
|   |-- backtesting.py                # Signal execution and target weights
|   |-- portfolio.py                  # Equity curve and portfolio metrics
|   |-- evaluation.py                 # Strategy and trade diagnostics
|   |-- benchmark.py                  # Executable benchmark strategies
|   `-- utils.py                      # Shared utilities and plotting
|
|-- tests/
|   |-- conftest.py
|   |-- test_data.py
|   |-- test_som.py
|   |-- test_forecaster.py
|   |-- test_pipeline.py
|   |-- test_backtesting.py
|   |-- test_portfolio.py
|   |-- test_evaluation.py
|   |-- test_benchmark.py
|   `-- test_utils.py
|
|-- benchmark_outputs/
|   |-- SPY_strategy_comparison.csv
|   |-- SPY_strategy_comparison.xlsx
|   |-- SPY_empirical_diagnostics.xlsx
|   `-- SPY_subperiod_analysis.xlsx
|
|-- run_benchmark.py                  # Downloads data and runs the SPY baseline comparison
|-- run_empirical_diagnostics.py       # Reconstructs daily diagnostics from the saved baseline workbook
|-- requirements.txt
|-- setup.py
`-- README.md
```

### Module responsibilities

| Module | Responsibility |
|---|---|
| `config.py` | SOM, forecasting, anomaly and split configuration |
| `data.py` | Return calculation, sliding windows, chronological split, purge gap and scaling |
| `som.py` | SOM initialisation, training, BMU assignment and cluster mapping |
| `inference.py` | New-observation inference and quantisation-error anomaly gate |
| `forecaster.py` | Cluster-conditional forward-return statistics and BUY / SELL / HOLD decisions |
| `pipeline.py` | Fit, prediction, holdout diagnostics, strategy backtest and benchmark comparison |
| `backtesting.py` | Signal-to-position conversion, position drift, turnover, costs and net returns |
| `portfolio.py` | Compounding, equity curve, drawdown and portfolio-level metrics |
| `evaluation.py` | Risk-adjusted performance, exposure, trade episodes and drawdown-duration diagnostics |
| `benchmark.py` | Buy-and-Hold, Moving Average and Cash benchmark execution and comparison |
| `utils.py` | Shared logging, metrics, data helpers and visualisations |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/som-algo-trading.git
cd som-algo-trading
```

Replace the repository URL with the actual repository URL if it differs.

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Linux / macOS
source venv/bin/activate

# Windows PowerShell
.\venv\Scripts\Activate.ps1
```

### 3. Install core and development dependencies

```bash
pip install -r requirements.txt
```

The core requirements include:

| Package | Purpose |
|---|---|
| `numpy` | Numerical arrays and calculations |
| `scikit-learn` | Standardisation and PCA initialisation support |
| `minisom` | Self-Organizing Map implementation |
| `matplotlib` | Optional visualisations |
| `pytest`, `pytest-cov` | Testing and coverage |

The `run_benchmark.py` example additionally uses `pandas`, `yfinance`, and `openpyxl` to download SPY data and write CSV/Excel outputs. Install them if they are not already available:

```bash
pip install pandas yfinance openpyxl
```

### 4. Install the package in editable mode

```bash
pip install -e .
```

### 5. Verify the installation

```bash
python -c "from som_algo_trading import SOMTradingPipeline, TradingConfig; print('OK')"
```

---

## Quick Start

The repository's primary runnable workflow is the SPY baseline experiment. It downloads daily adjusted SPY prices, fits the SOM pipeline, evaluates the SOM strategy against the Buy-and-Hold, Moving Average and Cash benchmarks, and saves the comparison outputs.

From the project root:

```bash
pip install -r requirements.txt
pip install pandas yfinance openpyxl
python run_benchmark.py
```

The comparison files are written to `benchmark_outputs/`. To reproduce the daily signal, position, return and equity diagnostics from the saved baseline workbook, run:

```bash
python run_empirical_diagnostics.py
```

The diagnostics script requires `benchmark_outputs/SPY_strategy_comparison.xlsx` to exist first. For a different asset or a custom price series, continue to [Using Your Own Data](#using-your-own-data).

---

## Using Your Own Data

### 1. Prepare a chronological price series

The pipeline expects a one-dimensional array of positive prices in chronological order:

```python
import numpy as np
import pandas as pd

prices_df = pd.read_csv(
    "prices.csv",
    parse_dates=["Date"],
    index_col="Date",
)
prices = prices_df["Close"].dropna().to_numpy(dtype=float)
```

Input prices must be finite, positive, one-dimensional, and chronologically ordered. The minimum sample length is constrained by the configured window size and the split/purge requirements; substantially longer histories are recommended for meaningful cluster estimation.

### 2. Configure the pipeline

```python
from som_algo_trading import TradingConfig, SOMTradingPipeline

config = TradingConfig(
    window_size=30,
    grid_rows=10,
    grid_cols=10,
    sigma=3.0,
    learning_rate=0.5,
    num_iterations=10_000,
    anomaly_threshold=None,       # Derive from training quantisation errors
    anomaly_percentile=95.0,
    min_cluster_samples=30,
    win_rate_threshold=0.60,
    expected_return_threshold=0.001,
    train_ratio=0.80,
    random_state=42,
)

pipeline = SOMTradingPipeline(config)
```

### 3. Fit the pipeline

```python
pipeline.fit(prices)
```

The fit process performs data engineering, SOM training, training-cluster mapping, anomaly-threshold estimation, and forecaster construction. The chronological test sample is retained for subsequent evaluation.

### 4. Generate a signal

Pass a recent chronological price series containing enough observations for the configured return window:

```python
live_prices = prices[-(config.window_size + 5):]
forecast = pipeline.predict(live_prices)
print(forecast.summary())
```

The forecast result exposes fields including:

```python
forecast.signal           # BUY, SELL, or HOLD
forecast.bmu              # BMU coordinates
forecast.n_matches       # Number of training observations in the BMU
forecast.expected_return # Conditional mean forward return, when available
forecast.win_rate        # Conditional win rate, when available
forecast.reason          # Explanation of the generated signal
```

A live prediction is based on the model and training-derived statistics fitted by `pipeline.fit()`.

---

## Configuration Reference

The defaults below are taken from `TradingConfig` in `config.py`.

| Parameter | Type | Default | Description |
|---|---|---:|---|
| `window_size` | `int` | `30` | Number of daily returns in each feature window |
| `grid_rows` | `int` | `10` | SOM grid rows |
| `grid_cols` | `int` | `10` | SOM grid columns |
| `sigma` | `float` | `3.0` | Initial neighbourhood radius |
| `learning_rate` | `float` | `0.5` | Initial SOM learning rate |
| `num_iterations` | `int` | `10000` | SOM training iterations |
| `anomaly_threshold` | `float \| None` | `None` | Explicit QE threshold; `None` uses a training-derived threshold |
| `anomaly_percentile` | `float` | `95.0` | Training QE percentile used when the threshold is automatic |
| `min_cluster_samples` | `int` | `30` | Minimum training observations in a BMU cluster to permit a directional signal |
| `win_rate_threshold` | `float` | `0.60` | Required conditional win-rate threshold |
| `expected_return_threshold` | `float` | `0.001` | Required absolute conditional mean-return threshold (0.1%) |
| `train_ratio` | `float` | `0.80` | Chronological training fraction before purge handling |
| `random_state` | `int \| None` | `42` | SOM random seed |

The grid recommendation helper is available as:

```python
rows, cols = TradingConfig.recommend_grid(n_windows=1000)
```

It returns a recommended grid shape; it does not automatically change an existing configuration.

---

## Pipeline and Data Alignment

### Fixed chronological holdout

The current implementation uses a **fixed chronological train-test holdout**. It is not a walk-forward retraining procedure.

The process is:

1. Calculate simple returns and construct overlapping windows with their subsequent-period return targets.
2. Determine the chronological split using `train_ratio`.
3. Purge the final `window_size` candidate training windows before the test split so that training forward-return targets do not overlap the test feature period.
4. Fit the scaler on retained training windows only, then transform the training and test windows.
5. Train the SOM and build its BMU cluster map using training windows only.
6. Derive the automatic anomaly threshold from training quantisation errors, unless an explicit threshold is configured.
7. Build the forecaster using training BMU assignments and training forward returns.
8. Apply the fitted SOM, anomaly gate and forecasting rules to held-out test windows without retraining.

### Important timing convention

Each test window `X_test[i]` is already paired with its subsequent-period return `y_test[i]`. The signal generated for that window is applied directly to that return. The benchmark engine uses the corresponding decision close and next-close return. No additional signal shift is performed.

### Pipeline methods

| Method | Purpose | Output |
|---|---|---|
| `pipeline.fit(prices)` | Fit preprocessing, SOM, anomaly gate and forecaster on the chronological training sample | Fitted pipeline |
| `pipeline.predict(live_prices)` | Generate a signal for a new observation | `ForecastResult` |
| `pipeline.backtest()` | Evaluate held-out signal counts, coverage, anomaly halts and directional hit rates | Dictionary of signal diagnostics; not a portfolio P&L simulation |
| `pipeline.backtest_strategy(...)` | Execute held-out SOM signals, value the portfolio and calculate trading/performance metrics | `StrategyBacktestResult` |
| `pipeline.compare_strategies(...)` | Compare the existing SOM holdout result with Buy-and-Hold, Moving Average and Cash | `BenchmarkComparisonResult` |

`backtest()` and `backtest_strategy()` use the same fixed held-out test sample. `backtest_strategy()` reuses the signal-generation path and sends the aligned signals and forward returns through the execution, portfolio and evaluation engines.

---

## Backtesting and Portfolio Accounting

The backtesting engine converts forecast labels into target portfolio weights.

### Signal-to-position rules

| Signal | `allow_short=True` | `allow_short=False` |
|---|---:|---:|
| BUY | `+position_size` | `+position_size` |
| SELL | `-position_size` | `0.0` |
| HOLD | Retain the existing position | Retain the existing position |

The target position is rebalanced when a BUY or SELL signal changes the target. HOLD does not force a rebalance. Between rebalances, the portfolio weight drifts with the asset return and portfolio net return.

### Return and cost accounting

The engine calculates gross exposure return and subtracts execution costs:

\[
r_t^{gross} = w_t r_t^{asset}, \qquad
r_t^{net} = r_t^{gross} - c_t.
\]

Turnover is calculated from the difference between the drifted pre-trade weight and the new target weight. Transaction costs and slippage are charged on traded notional using the configured basis-point assumptions. If `liquidate_at_end=True`, the final position is closed and the final exit cost is included in the final observation; otherwise the final position remains open and is reported as such.

This is a target-weight return model. It does not model individual shares, cash interest, financing, borrow fees, margin calls, order-book fills, or market impact beyond the configured slippage assumption.

### Portfolio accounting

`PortfolioEngine` compounds the net return series and returns an equity curve containing the initial capital plus one value per test observation. The return series retains every period, including HOLD or zero-return periods.

Portfolio and evaluation outputs include measures such as:

- Total return and CAGR
- Annualised volatility and Sharpe ratio
- Sortino ratio (evaluation output)
- Maximum drawdown and Calmar ratio
- Transaction costs and turnover
- Exposure and trading statistics
- Trade episodes, open/closed trade status and trade directions
- Drawdown duration and recovery duration

A trade is defined as a continuous non-zero position episode. Multiple BUY/HOLD observations during one uninterrupted long position do not count as separate trades.

---

## Strategy Benchmarking

The project includes four strategies in the baseline comparison:

| Strategy | Specification |
|---|---|
| SOM | SOM-derived BUY / SELL / HOLD signals with the training-derived anomaly gate |
| Buy-and-Hold | BUY on the first test observation, then HOLD; remains fully long |
| Moving Average | Long-only simple moving-average crossover |
| Cash | Remains uninvested throughout the test sample |

### Moving Average benchmark

The baseline uses a 20-day short SMA and a 50-day long SMA, calculated from original unscaled closing prices:

\[
SMA_{20,t} = \frac{1}{20}\sum_{j=0}^{19}P_{t-j}, \qquad
SMA_{50,t} = \frac{1}{50}\sum_{j=0}^{49}P_{t-j}.
\]
  
- BUY when `SMA20 > SMA50`.
- SELL when `SMA20 <= SMA50`; this exits to cash and does not open a short position.
- The averages use information available at the decision close, including the decision close itself.
- The signal is applied to the subsequent close-to-close return.
- If the long moving average cannot yet be calculated, the benchmark remains in cash.

### Fair comparison design

`pipeline.compare_strategies()` uses the same fixed chronological test returns for all four strategies. It reuses the existing SOM backtest and executes the benchmark signals through the same `BacktestEngine`, `PortfolioEngine`, and `StrategyEvaluator`. The moving-average strategy uses the original unscaled price history available at each test decision close, including pre-test history needed to calculate the moving averages.

For a matched executable comparison, pass the same execution, portfolio and evaluation configurations when generating the SOM result and benchmark strategies. The benchmark engine does not retrain or alter the SOM.

> Note: `StrategyEvaluator.run()` also exposes simple Buy-and-Hold and Cash reference metrics for an individual backtest. The full four-strategy executable comparison is provided by `pipeline.compare_strategies()` and `BenchmarkEngine`.

### Baseline execution assumptions

The SPY baseline experiment uses:

| Setting | Value |
|---|---:|
| Initial capital | `$100,000` |
| Target position size | `100%` |
| Transaction cost | `5 bps` |
| Slippage | `5 bps` |
| Combined assumed cost | `10 bps` per unit of turnover |
| SOM short selling | Enabled |
| Final liquidation | Disabled |
| Annualisation | `252` periods |
| Annual risk-free rate | `0%` |

These are modelling assumptions, not observed brokerage or market-impact estimates.

---

## Baseline SPY Experiment

The included `run_benchmark.py` script downloads adjusted SPY closing prices from Yahoo Finance, fits the SOM pipeline, executes the four-strategy comparison, and writes CSV and Excel outputs to `benchmark_outputs/`.

Run it from the project root:

```bash
python run_benchmark.py
```

### Experiment configuration

| Setting | Baseline value |
|---|---|
| Asset | SPY (SPDR S&P 500 ETF Trust) |
| Data source | Yahoo Finance (`yfinance`) |
| Download period | 10 years (`period="10y"`) |
| Frequency | Daily (`interval="1d"`) |
| Price input | Auto-adjusted Close |
| SOM window | 30 daily returns |
| SOM grid | 10 × 10 |
| SOM iterations | 10,000 |
| Minimum cluster observations | 30 |
| Training ratio | 80% before purge handling |
| Random seed | 42 |
| Moving Average | 20 / 50 trading days |
| Initial capital | `$100,000` |
| Annualisation | 252 trading periods |
| Risk-free rate | 0% |

### Reported baseline results

The following are the results recorded in the project's baseline comparison workbook. They are reported experiment outputs, not a guarantee of future performance.

| Metric | SOM | Buy-and-Hold | Moving Average | Cash |
|---|---:|---:|---:|---:|
| Total return | **23.40%** | 19.31% | 12.45% | 0.00% |
| CAGR | **11.25%** | 9.36% | 6.13% | 0.00% |
| Annualised volatility | 17.45% | 17.78% | 11.00% | 0.00% |
| Sharpe ratio | **0.698** | 0.592 | 0.596 | N/A |
| Sortino ratio | **1.025** | 0.861 | 0.802 | N/A |
| Maximum drawdown | -18.76% | -18.77% | **-9.28%** | 0.00% |
| Calmar ratio | 0.600 | 0.499 | **0.661** | N/A |
| Total turnover | 1.001 | 1.000 | 8.004 | 0.000 |
| Reported trade episodes | 1 | 1 | 4 | 0 |
| Average exposure | 96.58% | 100.00% | 75.25% | 0.00% |
| Transaction costs | `$100.10` | `$100.00` | `$807.19` | `$0.00` |
| Final equity | `$123,404.88` | `$119,307.29` | `$112,451.26` | `$100,000.00` |

### Interpretation and limitations

In this particular fixed holdout experiment, SOM recorded the highest total return, CAGR, Sharpe ratio and Sortino ratio. Its maximum drawdown was almost identical to Buy-and-Hold, while Moving Average had lower volatility and a smaller maximum drawdown.

The subsequent daily diagnostics recorded 29 BUY signals, zero SELL signals and 468 HOLD signals, including 34 anomaly-gated HOLD observations. The SOM position history contained one continuous long trade episode: it remained in cash for the initial 17 test observations, entered long, and stayed invested through the end of the sample. The reported 96.58% exposure is therefore consistent with a selective-entry strategy that subsequently remained invested, rather than frequent switching between long, short and cash positions.

The subperiod analysis also showed that the SOM-versus-Buy-and-Hold return advantage was concentrated in the first chronological segment. After SOM entered the market, the two strategies' segment returns were very close. The BUY-signal win rate and average forward return varied across segments.

These findings support a positive result for this baseline sample, but they do **not** establish persistent predictive superiority, statistical significance, or generalisability to other assets and periods. The experiment is a single fixed holdout evaluation.


---

## Reproducing Daily Empirical Diagnostics

The repository includes `run_empirical_diagnostics.py`, a post-baseline analysis script for reproducing the daily diagnostics used to interpret the SPY baseline experiment.

The script does not introduce a new trading strategy, change SOM thresholds, optimise parameters, or perform walk-forward retraining. It reconstructs the existing fixed-holdout experiment and exports its intermediate daily outputs for inspection.

### What the script does

1. Reads the saved baseline workbook and uses its `Price History` sheet as the input price series.
2. Fits the existing SOM pipeline with the baseline configuration: 30-return windows, a 10 × 10 SOM, 10,000 iterations, an 80% training ratio and random seed 42.
3. Calls the existing pipeline signal-diagnostic and benchmark-comparison methods.
4. Reuses the existing backtesting, portfolio and evaluation engines to obtain positions, returns, transaction costs, equity curves and drawdowns.
5. Compares reconstructed summary metrics with the saved baseline results.
6. Exports the daily diagnostics to a separate Excel workbook.

### Prerequisite

First run `run_benchmark.py`, or make sure the baseline workbook already exists at:

```text
benchmark_outputs/SPY_strategy_comparison.xlsx
```

The diagnostics script reads the saved price history from this workbook. It does **not** download fresh Yahoo Finance data itself. This keeps the reconstruction tied to the saved baseline data snapshot.

### Run the diagnostics

From the repository root:

```bash
python run_empirical_diagnostics.py
```

The script creates or replaces:

```text
benchmark_outputs/SPY_empirical_diagnostics.xlsx
```

### Workbook contents

The diagnostics workbook preserves the three original baseline sheets and adds the following sheets:

| Worksheet | Contents |
|---|---|
| `Strategy Comparison` | Original baseline performance comparison |
| `Experiment Details` | Original experiment settings |
| `Price History` | Saved adjusted SPY prices used for reconstruction |
| `Reconstructed Summary` | Performance metrics recalculated through the current pipeline |
| `Baseline Reconciliation` | Original versus reconstructed metrics and their differences |
| `Daily SOM Signals` | Decision date, return date, realised forward return, signal, BMU coordinates, quantisation error, anomaly flag and conditional cluster statistics |
| `Daily Positions` | Strategy signals, positions and turnover for SOM and the benchmarks |
| `Daily Returns` | Gross returns, transaction costs and net returns for each strategy |
| `Equity Curves` | Compounded portfolio values over the test period |
| `Drawdown Analysis` | Drawdown series for each strategy |
| `Signal Summary` | BUY / SELL / HOLD counts, anomaly halts, directional signal coverage and accuracy |
| `Position Summary` | Long, short and cash periods, exposure, entries, exits, reversals and turnover for SOM |

### Important interpretation notes

- The workbook uses the existing fixed chronological holdout. It is not a new independent test sample.
- Each SOM signal remains aligned with its already-associated subsequent-period return. The script does not apply an additional shift.
- Anomaly-halted observations are reported as a subset of HOLD observations, not as a fourth mutually exclusive signal.
- A continuous non-zero position episode is counted as one trade, even if several BUY or HOLD signals occur during that episode.
- The `Baseline Reconciliation` sheet is an audit aid. Investigate non-zero differences rather than silently treating reconstructed values as identical to the original baseline.
- The script re-fits the SOM using the saved baseline prices and configured random seed. Reproducibility may still depend on software and numerical-library versions; the reconciliation sheet makes any differences observable.

A supplementary workbook, `benchmark_outputs/SPY_subperiod_analysis.xlsx`, contains a descriptive four-segment chronological analysis of the saved daily portfolio returns and signal outcomes. The 497 test observations are divided into four approximately equal consecutive blocks (125, 124, 124 and 124 observations). Segment performance is compounded from a normalised starting value within each segment. These are descriptive slices of the same original holdout, not four independent out-of-sample tests. The subperiod workbook is a separate analysis output; it is not generated by `run_empirical_diagnostics.py`.

This script and its workbook are for empirical inspection. They are not required to use the core SOM package or generate a live forecast.

---

## Saving and Loading a Trained Pipeline

The fitted inference pipeline can be saved and loaded:

```python
# Save a fitted pipeline
pipeline.save("models/my_pipeline")

# Load it in a later session
from som_algo_trading import SOMTradingPipeline
loaded_pipeline = SOMTradingPipeline.load("models/my_pipeline")
forecast = loaded_pipeline.predict(live_prices)
print(forecast.summary())
```

The saved artefacts support inference. The original holdout arrays and price history are not persisted for reproducing `compare_strategies()`; fit the pipeline on the original chronological price series to run the holdout benchmark comparison again.

---

## Visualisations

Install Matplotlib if it is not already available:

```bash
pip install matplotlib
```

The utility module includes plotting helpers such as:

```python
from som_algo_trading.utils import (
    plot_u_matrix,
    plot_cluster_signals,
    plot_equity_curve,
)

plot_u_matrix(pipeline.som_core)
plot_cluster_signals(
    pipeline.forecaster,
    grid_rows=config.grid_rows,
    grid_cols=config.grid_cols,
)
```

The equity-curve plotting helper accepts the backtest output format documented in `utils.py`; use the portfolio result from `pipeline.backtest_strategy()` for portfolio-level analysis.

---

## Running the Tests

Install the test dependencies if needed:

```bash
pip install pytest pytest-cov
```

Run the complete suite from the project root:

```bash
pytest tests/ -v
```

Run with coverage:

```bash
pytest tests/ -v --cov=som_algo_trading --cov-report=term-missing
```

### Latest reported test status

**179 tests passed**, as confirmed by the project author on 14 December 2026. Re-run the suite after subsequent source-code changes; the result above records the latest reported verification for this project state.

The suite covers data engineering, SOM training, forecasting, pipeline integration, backtesting, portfolio accounting, evaluation, benchmark execution and utilities.

---

## Current Scope and Future Work

### Implemented in the current project

- Chronological return-window construction and purged holdout splitting
- Training-only scaling
- SOM training, BMU mapping and cluster-conditional return statistics
- Quantisation-error anomaly gate
- BUY / SELL / HOLD signal generation
- Fixed-holdout signal diagnostics
- Target-weight execution, position drift, turnover and assumed execution costs
- Portfolio compounding, equity curve and drawdown calculations
- Strategy-level and trade-level evaluation
- Buy-and-Hold, Moving Average and Cash benchmark comparison
- SPY baseline experiment and reproducible daily empirical diagnostics script/workbook
- Chronological subperiod analysis of the saved daily portfolio-return series

### Future research extensions

The following are not claimed as completed or validated by the current baseline:

- Starting-date and entry-timing sensitivity analysis
- Walk-forward or rolling-window retraining evaluation
- Evaluation across additional assets and market regimes
- SOM and benchmark parameter sensitivity
- Transaction-cost and slippage sensitivity
- Statistical uncertainty and significance assessment of signal performance

These extensions should be conducted without tuning parameters against the existing holdout sample and should preserve a clear distinction between model development data and genuinely out-of-sample evaluation data.

---

## Disclaimer

This software is provided for educational and research purposes only. It is not investment advice and does not constitute a recommendation to buy or sell any financial instrument. Backtested results depend on the data, assumptions, execution model and evaluation period used. Past performance does not guarantee future results. Real trading may involve additional costs, liquidity constraints, financing, taxes and execution risks not represented by this framework.
