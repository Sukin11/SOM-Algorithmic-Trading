"""
benchmark.py — Executable benchmark strategies for the SOM trading pipeline
----------------------------------------------------------------------------
Runs simple benchmark strategies over the exact same aligned test returns as
an already-completed SOM backtest.

Supported strategies
--------------------
- buy_and_hold: enter long on the first test observation and hold thereafter.
- moving_average: long-only 20/50 (configurable) simple moving-average rule.
- cash: remain uninvested for the entire test period.

Timing convention
-----------------
``decision_indices[i]`` identifies the closing-price observation available when
signal i is generated. The corresponding asset return is from that close to
the next close. Moving averages include the decision close, but never use a
future price. The supplied SOM BacktestResult is checked against these exact
price-to-next-price returns to guard against accidental misalignment.

The SOM strategy itself is not rerun or modified. Its existing BacktestResult
is included in the comparison, while the benchmark strategies are executed
through the same BacktestEngine, PortfolioEngine, and StrategyEvaluator.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional, Sequence

import numpy as np

from .backtesting import BacktestEngine, BacktestResult, ExecutionConfig
from .evaluation import EvaluationConfig, EvaluationResult, StrategyEvaluator
from .forecaster import Signal
from .portfolio import PortfolioConfig, PortfolioEngine, PortfolioResult


@dataclass(frozen=True)
class BenchmarkConfig:
    """Configuration for benchmark signal generation.

    Parameters
    ----------
    short_window:
        Number of closing prices in the short simple moving average.
    long_window:
        Number of closing prices in the long simple moving average.

    The strategy is long-only: BUY when short SMA is above long SMA; otherwise
    SELL to exit to cash. The execution engine is configured with
    ``allow_short=False`` for this benchmark regardless of the SOM setting.
    """

    short_window: int = 20
    long_window: int = 50

    def __post_init__(self) -> None:
        for name, value in (
            ("short_window", self.short_window),
            ("long_window", self.long_window),
        ):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
            ):
                raise TypeError(f"{name} must be an integer.")
            if value < 2:
                raise ValueError(f"{name} must be >= 2.")
        if self.short_window >= self.long_window:
            raise ValueError("short_window must be smaller than long_window.")


@dataclass
class StrategyRun:
    """Execution, portfolio, and evaluation results for one strategy."""

    backtest_result: BacktestResult
    portfolio_result: PortfolioResult
    evaluation_result: EvaluationResult


@dataclass
class BenchmarkComparisonResult:
    """Results for SOM and all benchmark strategies.

    ``strategies`` and ``signals`` use the keys ``som``, ``buy_and_hold``,
    ``moving_average``, and ``cash``. ``summary`` is a compact, directly
    comparable dictionary of portfolio and trading metrics.
    """

    strategies: Dict[str, StrategyRun]
    signals: Dict[str, np.ndarray]
    summary: Dict[str, dict]


class BenchmarkEngine:
    """Compare an existing SOM backtest with executable baseline strategies.

    Parameters
    ----------
    benchmark_config:
        Moving-average periods. Defaults to 20/50.
    execution_config:
        Execution assumptions for benchmark strategies. If omitted, the
        default ExecutionConfig is used. The supplied SOM BacktestResult is
        retained as-is and is not rerun under this configuration.
    portfolio_config:
        Portfolio valuation settings shared by all strategies. If omitted,
        defaults are used, with initial capital inherited from each
        BacktestResult.
    evaluation_config:
        Annualisation and risk-free-rate settings shared by all strategies.

    Notes
    -----
    The SOM result must already have been generated with the desired execution
    assumptions. For a fully matched comparison, pass the same execution and
    portfolio settings when generating the SOM result and this engine's
    benchmark strategies. The moving-average strategy is deliberately
    long-only; SOM short exposure, if enabled in its existing result, is
    reported rather than silently altered.
    """

    def __init__(
        self,
        benchmark_config: Optional[BenchmarkConfig] = None,
        execution_config: Optional[ExecutionConfig] = None,
        portfolio_config: Optional[PortfolioConfig] = None,
        evaluation_config: Optional[EvaluationConfig] = None,
    ) -> None:
        if benchmark_config is None:
            benchmark_config = BenchmarkConfig()
        if not isinstance(benchmark_config, BenchmarkConfig):
            raise TypeError("benchmark_config must be a BenchmarkConfig instance.")

        if execution_config is None:
            execution_config = ExecutionConfig()
        if not isinstance(execution_config, ExecutionConfig):
            raise TypeError("execution_config must be an ExecutionConfig instance.")

        if portfolio_config is None:
            portfolio_config = PortfolioConfig()
        if not isinstance(portfolio_config, PortfolioConfig):
            raise TypeError("portfolio_config must be a PortfolioConfig instance.")

        if evaluation_config is None:
            evaluation_config = EvaluationConfig()
        if not isinstance(evaluation_config, EvaluationConfig):
            raise TypeError("evaluation_config must be an EvaluationConfig instance.")

        self.benchmark_config = benchmark_config
        self.execution_config = execution_config
        self.portfolio_config = portfolio_config
        self.evaluation_config = evaluation_config

    @staticmethod
    def buy_and_hold_signals(n_periods: int) -> np.ndarray:
        """Return BUY for the first period and HOLD for all later periods."""
        n_periods = BenchmarkEngine._validate_period_count(n_periods)
        signals = np.full(n_periods, Signal.HOLD, dtype=object)
        if n_periods:
            signals[0] = Signal.BUY
        return signals

    @staticmethod
    def cash_signals(n_periods: int) -> np.ndarray:
        """Return HOLD for every period, keeping the portfolio in cash."""
        n_periods = BenchmarkEngine._validate_period_count(n_periods)
        return np.full(n_periods, Signal.HOLD, dtype=object)

    def moving_average_signals(
        self,
        price_history: Sequence[float],
        decision_indices: Sequence[int],
    ) -> np.ndarray:
        """Generate causal, long-only moving-average crossover signals.

        At each decision index, both moving averages use closing prices up to
        and including that index. If insufficient history exists for the long
        moving average, the signal is HOLD (flat) until it becomes available.
        """
        prices = self._validate_prices(price_history)
        indices = self._validate_decision_indices(decision_indices, len(prices))

        short_window = int(self.benchmark_config.short_window)
        long_window = int(self.benchmark_config.long_window)
        signals = np.full(len(indices), Signal.HOLD, dtype=object)

        cumulative = np.concatenate(([0.0], np.cumsum(prices, dtype=float)))
        for i, end_idx in enumerate(indices):
            if end_idx + 1 < long_window:
                continue

            short_start = end_idx + 1 - short_window
            long_start = end_idx + 1 - long_window
            short_sma = (
                cumulative[end_idx + 1] - cumulative[short_start]
            ) / short_window
            long_sma = (
                cumulative[end_idx + 1] - cumulative[long_start]
            ) / long_window

            signals[i] = (
                Signal.BUY if short_sma > long_sma else Signal.SELL
            )

        return signals

    def run(
        self,
        som_backtest_result: BacktestResult,
        price_history: Sequence[float],
        decision_indices: Sequence[int],
    ) -> BenchmarkComparisonResult:
        """Run benchmark strategies and compare them with an existing SOM run.

        Parameters
        ----------
        som_backtest_result:
            The completed SOM BacktestResult for the fixed holdout period.
        price_history:
            Original, chronological, unscaled closing-price history. It must
            include the historical observations needed for the long SMA and
            the next-close observations corresponding to test returns.
        decision_indices:
            Integer indices into ``price_history``. Each index is the close
            at which its signal is formed; the associated return is from that
            close to the following close.
        """
        if not isinstance(som_backtest_result, BacktestResult):
            raise TypeError("som_backtest_result must be a BacktestResult.")

        prices = self._validate_prices(price_history)
        indices = self._validate_decision_indices(decision_indices, len(prices))
        asset_returns = np.asarray(som_backtest_result.asset_returns, dtype=float)

        if asset_returns.ndim != 1:
            raise ValueError("SOM asset_returns must be one-dimensional.")
        if len(indices) != len(asset_returns):
            raise ValueError(
                "decision_indices must match the number of SOM test returns."
            )
        if not np.all(np.isfinite(asset_returns)):
            raise ValueError("SOM asset_returns must contain only finite values.")
        if np.any(asset_returns < -1.0):
            raise ValueError("SOM asset_returns cannot be below -1.0.")

        som_turnover = np.asarray(som_backtest_result.turnover, dtype=float)
        som_costs = np.asarray(
            som_backtest_result.transaction_costs, dtype=float
        )
        if (
            som_turnover.ndim != 1
            or som_costs.ndim != 1
            or len(som_turnover) != len(asset_returns)
            or len(som_costs) != len(asset_returns)
            or not np.all(np.isfinite(som_turnover))
            or not np.all(np.isfinite(som_costs))
            or np.any(som_turnover < 0.0)
            or np.any(som_costs < 0.0)
        ):
            raise ValueError(
                "SOM turnover and transaction-cost arrays must be finite, "
                "non-negative, and match the test-period length."
            )

        active_turnover = som_turnover > 0.0
        if np.any(active_turnover):
            observed_cost_rates = som_costs[active_turnover] / som_turnover[active_turnover]
            expected_cost_rate = (
                float(self.execution_config.transaction_cost_bps)
                + float(self.execution_config.slippage_bps)
            ) / 10_000.0
            if not np.allclose(
                observed_cost_rates,
                expected_cost_rate,
                rtol=1e-8,
                atol=1e-12,
            ):
                raise ValueError(
                    "execution_config transaction_cost_bps and slippage_bps "
                    "must match the effective cost rate in the SOM backtest."
                )

        price_implied_returns = prices[indices + 1] / prices[indices] - 1.0
        if not np.allclose(
            price_implied_returns,
            asset_returns,
            rtol=1e-8,
            atol=1e-10,
        ):
            raise ValueError(
                "price_history and decision_indices do not reproduce the "
                "SOM BacktestResult.asset_returns. Check test-period alignment."
            )

        n_periods = len(asset_returns)
        timestamps = som_backtest_result.timestamps
        if timestamps is not None:
            timestamps = np.asarray(timestamps)
            if timestamps.ndim != 1 or len(timestamps) != n_periods:
                raise ValueError("SOM timestamps must match the test-period length.")

        # Use the SOM run's starting capital for every portfolio and benchmark
        # execution result. This prevents different initial-capital settings
        # from contaminating currency-valued costs or final-equity comparisons.
        shared_initial_capital = float(som_backtest_result.initial_capital)
        base_execution_config = replace(
            self.execution_config,
            initial_capital=shared_initial_capital,
        )
        shared_portfolio_config = self.portfolio_config
        if shared_portfolio_config.initial_capital is None:
            shared_portfolio_config = replace(
                shared_portfolio_config,
                initial_capital=shared_initial_capital,
            )

        som_run = self._evaluate_existing_som(
            som_backtest_result, shared_portfolio_config
        )
        runs: Dict[str, StrategyRun] = {"som": som_run}
        signals: Dict[str, np.ndarray] = {
            "som": np.asarray(som_backtest_result.signals, dtype=object).copy()
        }

        benchmark_signal_map = {
            "buy_and_hold": self.buy_and_hold_signals(n_periods),
            "moving_average": self.moving_average_signals(prices, indices),
            "cash": self.cash_signals(n_periods),
        }

        for name, strategy_signals in benchmark_signal_map.items():
            strategy_execution_config = base_execution_config
            if name == "moving_average":
                # A conventional MA exit moves to cash, not to a short position.
                strategy_execution_config = replace(
                    base_execution_config, allow_short=False
                )

            backtest = BacktestEngine(strategy_execution_config).run(
                strategy_signals,
                asset_returns,
                timestamps=timestamps,
            )
            runs[name] = self._evaluate_backtest(
                backtest, shared_portfolio_config
            )
            signals[name] = strategy_signals.copy()

        summary = {
            name: self._build_summary(run)
            for name, run in runs.items()
        }

        return BenchmarkComparisonResult(
            strategies=runs,
            signals=signals,
            summary=summary,
        )

    def _evaluate_existing_som(
        self,
        backtest_result: BacktestResult,
        portfolio_config: PortfolioConfig,
    ) -> StrategyRun:
        return self._evaluate_backtest(backtest_result, portfolio_config)

    def _evaluate_backtest(
        self,
        backtest_result: BacktestResult,
        portfolio_config: PortfolioConfig,
    ) -> StrategyRun:
        portfolio = PortfolioEngine(portfolio_config).run(backtest_result)
        evaluation = StrategyEvaluator(self.evaluation_config).run(backtest_result)
        return StrategyRun(
            backtest_result=backtest_result,
            portfolio_result=portfolio,
            evaluation_result=evaluation,
        )

    @staticmethod
    def _build_summary(strategy_run: StrategyRun) -> dict:
        portfolio_metrics = strategy_run.portfolio_result.metrics
        evaluation_metrics = strategy_run.evaluation_result.strategy_metrics
        trading_metrics = strategy_run.evaluation_result.trading_metrics

        return {
            "n_periods": int(portfolio_metrics["n_periods"]),
            "total_return": float(portfolio_metrics["total_return"]),
            "cagr": float(portfolio_metrics["cagr"]),
            "annualised_volatility": float(
                portfolio_metrics["annualised_volatility"]
            ),
            "sharpe_ratio": float(portfolio_metrics["sharpe_ratio"]),
            "sortino_ratio": float(evaluation_metrics["sortino_ratio"]),
            "max_drawdown": float(portfolio_metrics["max_drawdown"]),
            "calmar_ratio": float(portfolio_metrics["calmar_ratio"]),
            "max_drawdown_duration": int(
                evaluation_metrics["max_drawdown_duration"]
            ),
            "longest_recovery_periods": int(
                evaluation_metrics["longest_recovery_periods"]
            ),
            "total_turnover": float(trading_metrics["total_turnover"]),
            "n_trades": int(trading_metrics["n_trades"]),
            "exposure": float(trading_metrics["exposure"]),
            "total_transaction_costs": float(
                portfolio_metrics["total_transaction_costs"]
            ),
            "total_transaction_costs_return": float(
                trading_metrics["total_transaction_costs_return"]
            ),
            "final_equity": float(portfolio_metrics["final_equity"]),
        }

    @staticmethod
    def _validate_period_count(n_periods: int) -> int:
        if (
            isinstance(n_periods, (bool, np.bool_))
            or not isinstance(n_periods, (int, np.integer))
        ):
            raise TypeError("n_periods must be an integer.")
        if n_periods < 0:
            raise ValueError("n_periods must be >= 0.")
        return int(n_periods)

    @staticmethod
    def _validate_prices(price_history: Sequence[float]) -> np.ndarray:
        prices = np.asarray(price_history, dtype=float)
        if prices.ndim != 1:
            raise ValueError("price_history must be one-dimensional.")
        if len(prices) < 2:
            raise ValueError("price_history must contain at least two prices.")
        if not np.all(np.isfinite(prices)):
            raise ValueError("price_history must contain only finite values.")
        if np.any(prices <= 0.0):
            raise ValueError("All prices must be strictly positive.")
        return prices

    @staticmethod
    def _validate_decision_indices(
        decision_indices: Sequence[int], price_count: int
    ) -> np.ndarray:
        raw = np.asarray(decision_indices)
        if raw.ndim != 1:
            raise ValueError("decision_indices must be one-dimensional.")
        if raw.dtype.kind not in "iu" or raw.dtype.kind == "b":
            raise TypeError("decision_indices must contain integers.")
        indices = raw.astype(np.int64, copy=True)
        if np.any(indices < 0) or np.any(indices >= price_count - 1):
            raise ValueError(
                "decision_indices must identify prices with a following close."
            )
        if len(indices) > 1 and np.any(np.diff(indices) <= 0):
            raise ValueError("decision_indices must be strictly increasing.")
        return indices
