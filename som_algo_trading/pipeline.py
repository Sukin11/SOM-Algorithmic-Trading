"""
pipeline.py — End-to-End SOM Trading Orchestrator
--------------------------------------------------
Connects the four project phases behind a sklearn-style API:

    fit(prices)       : Phase 1 data engineering + Phase 2 SOM training,
                        then configures Phase 3 and Phase 4.
    predict(prices)   : Live inference / anomaly gate + statistical forecast.
    backtest()        : Fixed chronological holdout signal diagnostics.
    backtest_strategy(): Holdout execution, portfolio accounting and evaluation.
    save(directory)   : Persist fitted components needed for inference.
    load(directory)   : Restore a fitted pipeline.

Important:
    backtest() is NOT a walk-forward retraining procedure. The SOM and
    forecasting engine are fitted once on the training period, then applied
    to the fixed held-out test period.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List

import numpy as np

from .config import TradingConfig
from .data import DataEngineer
from .forecaster import ForecastingEngine, ForecastResult, Signal
from .inference import InferenceResult, LiveInference
from .som import SOMCore
from .backtesting import BacktestEngine, BacktestResult, ExecutionConfig
from .portfolio import PortfolioConfig, PortfolioEngine, PortfolioResult
from .evaluation import EvaluationConfig, EvaluationResult, StrategyEvaluator
from .benchmark import BenchmarkConfig, BenchmarkEngine, BenchmarkComparisonResult

logger = logging.getLogger(__name__)


@dataclass
class StrategyBacktestResult:
    """Combined execution, portfolio and evaluation output for a holdout test."""

    signal_diagnostics: dict
    backtest_result: BacktestResult
    portfolio_result: PortfolioResult
    evaluation_result: EvaluationResult


class SOMTradingPipeline:
    """End-to-end SOM-based algorithmic trading pipeline."""

    def __init__(self, config: Optional[TradingConfig] = None) -> None:
        if config is None:
            config = TradingConfig()
        if not isinstance(config, TradingConfig):
            raise TypeError("config must be a TradingConfig instance.")
        self.config = config
        self.config.validate()

        self.data_engineer: Optional[DataEngineer] = None
        self.som_core: Optional[SOMCore] = None
        self.live_inference: Optional[LiveInference] = None
        self.forecaster: Optional[ForecastingEngine] = None

        self.X_test: Optional[np.ndarray] = None
        self.y_test: Optional[np.ndarray] = None
        # Original prices and decision-close indices are retained only for
        # this fitted holdout session. They are required by price-based
        # benchmark strategies such as moving-average crossover.
        self._benchmark_price_history: Optional[np.ndarray] = None
        self._test_decision_indices: Optional[np.ndarray] = None
        self.is_fitted: bool = False

    # ------------------------------------------------------------------ #
    # Fit                                                                #
    # ------------------------------------------------------------------ #

    def fit(self, prices: np.ndarray) -> "SOMTradingPipeline":
        """
        Fit the data scaler, SOM, anomaly threshold and forecasting engine.

        `prices` must be a chronological series. No shuffling is performed.
        """
        cfg = self.config
        cfg.validate()

        # A failed refit must not leave a partially fitted pipeline usable.
        self.is_fitted = False
        self.data_engineer = None
        self.som_core = None
        self.live_inference = None
        self.forecaster = None
        self.X_test = None
        self.y_test = None
        self._benchmark_price_history = None
        self._test_decision_indices = None

        logger.info("=== SOMTradingPipeline.fit() START ===")

        # ---- Phase 1: Data engineering -------------------------------- #
        logger.info("Phase 1 — Data Engineering")
        data_engineer = DataEngineer(window_size=cfg.window_size)
        X_train, y_train, X_test, y_test = data_engineer.fit_transform(
            prices, train_ratio=cfg.train_ratio
        )
        price_history = np.asarray(prices, dtype=float).copy()

        # Reconstruct the exact close at which each test signal is formed.
        # DataEngineer defines y_i = r_(i + window_size), so the decision
        # close is P_(i + window_size), and its forward return ends at the
        # following close. This mirrors DataEngineer's chronological split.
        n_candidate_windows = (len(price_history) - 1) - cfg.window_size
        split_index = int(n_candidate_windows * cfg.train_ratio)
        test_decision_indices = np.arange(
            split_index + cfg.window_size,
            len(price_history) - 1,
            dtype=np.int64,
        )

        # Explicit alignment checks: each training window must have exactly
        # one T+1 return, and the same must hold for the test set.
        if len(X_train) != len(y_train):
            raise RuntimeError(
                "Training feature/target misalignment: "
                f"{len(X_train)} windows but {len(y_train)} forward returns."
            )
        if len(X_test) != len(y_test):
            raise RuntimeError(
                "Test feature/target misalignment: "
                f"{len(X_test)} windows but {len(y_test)} forward returns."
            )
        if len(test_decision_indices) != len(y_test):
            raise RuntimeError(
                "Benchmark price/return alignment failure: "
                f"{len(test_decision_indices)} decision indices but "
                f"{len(y_test)} test returns."
            )
        if X_train.shape[1] != cfg.window_size or X_test.shape[1] != cfg.window_size:
            raise RuntimeError("Feature width does not match config.window_size.")

        # ---- Phase 2: SOM training ------------------------------------ #
        logger.info("Phase 2 — SOM Training")
        som_core = SOMCore(
            grid_rows=cfg.grid_rows,
            grid_cols=cfg.grid_cols,
            window_size=cfg.window_size,
            sigma=cfg.sigma,
            learning_rate=cfg.learning_rate,
            num_iterations=cfg.num_iterations,
            random_state=cfg.random_state,
        )
        som_core.fit(X_train)
        cluster_map = som_core.build_cluster_map(X_train)

        # Check the cluster map is a complete partition of training rows.
        mapped_indices = [
            idx for indices in cluster_map.values() for idx in indices
        ]
        if sorted(mapped_indices) != list(range(len(X_train))):
            raise RuntimeError(
                "SOM cluster_map does not contain each training index exactly once."
            )

        # ---- Phase 3: Anomaly threshold and live inference ------------ #
        if cfg.anomaly_threshold is None:
            if not 0.0 < cfg.anomaly_percentile < 100.0:
                raise ValueError("anomaly_percentile must be between 0 and 100.")
            threshold = LiveInference.set_threshold_from_training(
                data_engineer,
                som_core,
                percentile=cfg.anomaly_percentile,
            )
        else:
            threshold = float(cfg.anomaly_threshold)
            if not np.isfinite(threshold) or threshold < 0:
                raise ValueError(
                    "anomaly_threshold must be finite and non-negative."
                )
            logger.info(
                "Using user-supplied anomaly threshold: %.6f", threshold
            )

        live_inference = LiveInference(
            data_engineer=data_engineer,
            som_core=som_core,
            anomaly_threshold=threshold,
        )

        # ---- Phase 4: Forecasting engine ------------------------------ #
        forecaster = ForecastingEngine(
            cluster_map=cluster_map,
            forward_returns=y_train,
            min_cluster_samples=cfg.min_cluster_samples,
            win_rate_threshold=cfg.win_rate_threshold,
            expected_return_threshold=cfg.expected_return_threshold,
        )

        # Commit fitted components only after all phases succeed.
        self.data_engineer = data_engineer
        self.som_core = som_core
        self.live_inference = live_inference
        self.forecaster = forecaster
        self.X_test = X_test
        self.y_test = y_test
        self._benchmark_price_history = price_history
        self._test_decision_indices = test_decision_indices
        self.is_fitted = True

        occupancy = som_core.cluster_occupancy()
        logger.info(
            "Training complete | train=%d test=%d | occupied_nodes=%d/%d "
            "| anomaly_threshold=%.6f",
            len(X_train),
            len(X_test),
            occupancy["occupied_nodes"],
            occupancy["total_nodes"],
            threshold,
        )
        logger.info("=== SOMTradingPipeline.fit() COMPLETE ===")
        return self

    # ------------------------------------------------------------------ #
    # Predict                                                            #
    # ------------------------------------------------------------------ #

    def predict(self, live_prices: np.ndarray) -> ForecastResult:
        """
        Generate a current BUY / SELL / HOLD forecast.

        The supplied prices must include at least window_size + 1 closing
        prices, so that window_size daily returns can be calculated.
        """
        self._check_fitted()

        inference_result: InferenceResult = self.live_inference.run(live_prices)

        if not inference_result.is_ok:
            return ForecastResult(
                signal=Signal.HOLD,
                bmu=(-1, -1),
                n_matches=0,
                expected_return=None,
                win_rate=None,
                reason=inference_result.message,
            )

        return self.forecaster.predict(inference_result.bmu)

    # ------------------------------------------------------------------ #
    # Backtest                                                           #
    # ------------------------------------------------------------------ #

    def backtest(self) -> dict:
        """
        Evaluate signals on the fixed chronological holdout set.

        The SOM and forecasting engine are fitted once on the training set.
        Each held-out test window is mapped to its BMU; the anomaly gate and
        forecasting rules are then applied. Its aligned y_test value is used
        only for evaluation.

        This is a fixed holdout backtest, NOT walk-forward retraining and
        NOT a portfolio/P&L simulation.

        Returns the original result keys plus useful coverage diagnostics.
        `n_hold` includes anomaly-halted observations; `n_halted` is a subset
        of `n_hold`.
        """
        self._check_fitted()

        if self.X_test is None or self.y_test is None or len(self.X_test) == 0:
            raise RuntimeError("No test data available. Call fit() first.")

        if len(self.X_test) != len(self.y_test):
            raise RuntimeError(
                "Test feature/target lengths differ; refusing to backtest."
            )

        signals: List[ForecastResult] = []
        n_halted = 0

        for vec in self.X_test:
            bmu = self.som_core.get_bmu(vec)
            qe = self.som_core.quantization_error(vec)

            if qe > self.live_inference.anomaly_threshold:
                n_halted += 1
                result = ForecastResult(
                    signal=Signal.HOLD,
                    bmu=(-1, -1),
                    n_matches=0,
                    expected_return=None,
                    win_rate=None,
                    reason=(
                        "HALTED: High quantisation error on test window "
                        f"(QE={qe:.6f}, "
                        f"threshold={self.live_inference.anomaly_threshold:.6f})."
                    ),
                )
            else:
                result = self.forecaster.predict(bmu)

            signals.append(result)

        actual = np.asarray(self.y_test, dtype=float)
        buy_mask = np.array([s.signal == Signal.BUY for s in signals])
        sell_mask = np.array([s.signal == Signal.SELL for s in signals])
        hold_mask = np.array([s.signal == Signal.HOLD for s in signals])

        n_buy = int(buy_mask.sum())
        n_sell = int(sell_mask.sum())
        n_hold = int(hold_mask.sum())
        n_test = len(signals)
        n_directional = n_buy + n_sell

        buy_correct = int(np.sum(actual[buy_mask] > 0)) if n_buy else 0
        sell_correct = int(np.sum(actual[sell_mask] < 0)) if n_sell else 0
        correct = buy_correct + sell_correct

        accuracy = (
            correct / n_directional if n_directional else float("nan")
        )
        buy_win_rate = (
            float(np.mean(actual[buy_mask] > 0))
            if n_buy else float("nan")
        )
        sell_win_rate = (
            float(np.mean(actual[sell_mask] < 0))
            if n_sell else float("nan")
        )

        result_dict = {
            # Original public result keys retained for compatibility.
            "signals": signals,
            "actual_returns": actual,
            "accuracy": accuracy,
            "buy_win_rate": buy_win_rate,
            "sell_win_rate": sell_win_rate,
            "n_buy": n_buy,
            "n_sell": n_sell,
            "n_hold": n_hold,
            "n_halted": n_halted,

            # Additional diagnostic fields.
            "n_test": n_test,
            "n_directional": n_directional,
            "signal_coverage": (
                n_directional / n_test if n_test else float("nan")
            ),
            "halt_rate": n_halted / n_test if n_test else float("nan"),
            "buy_correct": buy_correct,
            "sell_correct": sell_correct,
        }

        logger.info(
            "Holdout backtest | test=%d BUY=%d (WR=%.3f) "
            "SELL=%d (WR=%.3f) HOLD=%d HALTED=%d "
            "coverage=%.3f directional_accuracy=%.3f",
            n_test,
            n_buy,
            buy_win_rate if n_buy else float("nan"),
            n_sell,
            sell_win_rate if n_sell else float("nan"),
            n_hold,
            n_halted,
            result_dict["signal_coverage"],
            accuracy,
        )
        return result_dict

    def backtest_strategy(
        self,
        execution_config: Optional[ExecutionConfig] = None,
        portfolio_config: Optional[PortfolioConfig] = None,
        evaluation_config: Optional[EvaluationConfig] = None,
    ) -> StrategyBacktestResult:
        """
        Run execution, portfolio accounting and strategy evaluation on the
        existing fixed chronological holdout set.

        The SOM and forecasting engine are not retrained. Signals are
        generated from X_test and paired with their already-aligned y_test
        forward returns. No additional shifting is performed.

        This is a fixed holdout strategy simulation, not walk-forward
        retraining. The existing backtest() signal-diagnostic interface is
        preserved and its output is included as signal_diagnostics.
        """
        self._check_fitted()

        if self.X_test is None or self.y_test is None or len(self.X_test) == 0:
            raise RuntimeError("No test data available. Call fit() first.")
        if len(self.X_test) != len(self.y_test):
            raise RuntimeError(
                "Test feature/target lengths differ; refusing to backtest."
            )

        # Only construct defaults when an argument is omitted. Using ``or``
        # here would silently replace invalid but falsy values (e.g. {}) with
        # defaults before the type checks can reject them.
        if execution_config is None:
            execution_config = ExecutionConfig()
        if portfolio_config is None:
            portfolio_config = PortfolioConfig()
        if evaluation_config is None:
            evaluation_config = EvaluationConfig()

        if not isinstance(execution_config, ExecutionConfig):
            raise TypeError("execution_config must be an ExecutionConfig.")
        if not isinstance(portfolio_config, PortfolioConfig):
            raise TypeError("portfolio_config must be a PortfolioConfig.")
        if not isinstance(evaluation_config, EvaluationConfig):
            raise TypeError("evaluation_config must be an EvaluationConfig.")

        # Reuse the established signal-generation path so anomaly gating,
        # forecast rules and diagnostic counts remain identical to backtest().
        signal_diagnostics = self.backtest()
        forecast_signals = signal_diagnostics["signals"]
        execution_signals = [
            str(getattr(forecast.signal, "value", forecast.signal))
            for forecast in forecast_signals
        ]

        # DataEngineer has already aligned each test window with its next
        # period return. The signal at index i is applied to y_test[i].
        execution_result = BacktestEngine(execution_config).run(
            execution_signals,
            np.asarray(self.y_test, dtype=float),
        )
        portfolio_result = PortfolioEngine(portfolio_config).run(execution_result)
        evaluation_result = StrategyEvaluator(evaluation_config).run(execution_result)

        logger.info(
            "Strategy backtest complete | periods=%d | trades=%d | "
            "total_return=%.4f | max_drawdown=%.4f",
            len(execution_result.net_returns),
            evaluation_result.trading_metrics["n_trades"],
            portfolio_result.metrics["total_return"],
            portfolio_result.metrics["max_drawdown"],
        )

        return StrategyBacktestResult(
            signal_diagnostics=signal_diagnostics,
            backtest_result=execution_result,
            portfolio_result=portfolio_result,
            evaluation_result=evaluation_result,
        )

    def compare_strategies(
        self,
        benchmark_config: Optional[BenchmarkConfig] = None,
        execution_config: Optional[ExecutionConfig] = None,
        portfolio_config: Optional[PortfolioConfig] = None,
        evaluation_config: Optional[EvaluationConfig] = None,
    ) -> BenchmarkComparisonResult:
        """Compare SOM with Buy-and-Hold, Moving Average, and Cash.

        All strategies use the same fixed chronological test returns. The
        moving-average benchmark uses the original unscaled closing prices
        available at each test decision close, including pre-test history.
        Its signal at a close is applied to the return ending at the next
        close. The existing SOM signal-generation and execution paths are
        reused; no additional signal shifting or SOM retraining occurs.

        A loaded pipeline cannot reproduce this holdout comparison because
        the original holdout prices and test arrays are intentionally not
        persisted by :meth:`save`.
        """
        self._check_fitted()

        if (
            self.X_test is None
            or self.y_test is None
            or len(self.X_test) == 0
            or self._benchmark_price_history is None
            or self._test_decision_indices is None
        ):
            raise RuntimeError(
                "No holdout price/test data available. Fit the pipeline on "
                "the original chronological price series before comparing strategies."
            )

        # Normalize omitted configs once so the SOM and benchmark runs use
        # precisely the same execution, valuation, and evaluation settings.
        if execution_config is None:
            execution_config = ExecutionConfig()
        if portfolio_config is None:
            portfolio_config = PortfolioConfig()
        if evaluation_config is None:
            evaluation_config = EvaluationConfig()

        # backtest_strategy performs the authoritative type checks and
        # generates the SOM result through the existing validated pathway.
        som_result = self.backtest_strategy(
            execution_config=execution_config,
            portfolio_config=portfolio_config,
            evaluation_config=evaluation_config,
        )

        benchmark_engine = BenchmarkEngine(
            benchmark_config=benchmark_config,
            execution_config=execution_config,
            portfolio_config=portfolio_config,
            evaluation_config=evaluation_config,
        )
        comparison = benchmark_engine.run(
            som_backtest_result=som_result.backtest_result,
            price_history=self._benchmark_price_history,
            decision_indices=self._test_decision_indices,
        )

        logger.info(
            "Strategy comparison complete | strategies=%s | periods=%d",
            sorted(comparison.strategies),
            len(self.y_test),
        )
        return comparison

    # ------------------------------------------------------------------ #
    # Persistence                                                        #
    # ------------------------------------------------------------------ #

    def save(self, directory: str | Path) -> None:
        """
        Persist the fitted inference pipeline.

        Saved files:
            config.pkl
            data_engineer_scaler.pkl
            som_core.pkl
            y_train.npy
        """
        self._check_fitted()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        with open(directory / "config.pkl", "wb") as fh:
            pickle.dump(self.config, fh)

        self.data_engineer.save_scaler(
            directory / "data_engineer_scaler.pkl"
        )
        self.som_core.save(directory / "som_core.pkl")
        np.save(
            directory / "y_train.npy",
            self.forecaster.forward_returns,
        )

        logger.info("Pipeline saved -> %s", directory)

    @classmethod
    def load(cls, directory: str | Path) -> "SOMTradingPipeline":
        """Restore a fitted pipeline from a directory created by save()."""
        directory = Path(directory)

        required_files = [
            "config.pkl",
            "data_engineer_scaler.pkl",
            "som_core.pkl",
            "y_train.npy",
        ]
        missing = [
            name for name in required_files
            if not (directory / name).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Cannot load pipeline; missing files: {', '.join(missing)}"
            )

        with open(directory / "config.pkl", "rb") as fh:
            config = pickle.load(fh)

        pipeline = cls(config)

        data_engineer = DataEngineer(window_size=config.window_size)
        data_engineer.load_scaler(
            directory / "data_engineer_scaler.pkl"
        )

        som_core = SOMCore.load(directory / "som_core.pkl")
        y_train = np.load(directory / "y_train.npy", allow_pickle=False)

        if y_train.ndim != 1 or not np.all(np.isfinite(y_train)):
            raise ValueError("Saved y_train must be a finite 1-D array.")

        if som_core.n_training_samples_ != len(y_train):
            raise ValueError(
                "Saved SOM training sample count does not match saved "
                "forward-return count. The model files may come from "
                "different training runs."
            )

        threshold = config.anomaly_threshold
        if threshold is None:
            if not 0.0 < config.anomaly_percentile < 100.0:
                raise ValueError("anomaly_percentile must be between 0 and 100.")
            threshold = LiveInference.set_threshold_from_training(
                data_engineer,
                som_core,
                percentile=config.anomaly_percentile,
            )
        else:
            threshold = float(threshold)
            if not np.isfinite(threshold) or threshold < 0:
                raise ValueError(
                    "anomaly_threshold must be finite and non-negative."
                )

        live_inference = LiveInference(
            data_engineer=data_engineer,
            som_core=som_core,
            anomaly_threshold=threshold,
        )
        forecaster = ForecastingEngine(
            cluster_map=som_core.cluster_map,
            forward_returns=y_train,
            min_cluster_samples=config.min_cluster_samples,
            win_rate_threshold=config.win_rate_threshold,
            expected_return_threshold=config.expected_return_threshold,
        )

        pipeline.data_engineer = data_engineer
        pipeline.som_core = som_core
        pipeline.live_inference = live_inference
        pipeline.forecaster = forecaster
        # Test arrays are not persisted; a loaded pipeline supports live
        # inference but cannot reproduce the original holdout backtest.
        pipeline.X_test = None
        pipeline.y_test = None
        pipeline._benchmark_price_history = None
        pipeline._test_decision_indices = None
        pipeline.is_fitted = True

        logger.info("Pipeline loaded <- %s", directory)
        return pipeline

    # ------------------------------------------------------------------ #
    # Internal                                                           #
    # ------------------------------------------------------------------ #

    def _check_fitted(self) -> None:
        if (
            not self.is_fitted
            or self.data_engineer is None
            or self.som_core is None
            or self.live_inference is None
            or self.forecaster is None
        ):
            raise RuntimeError("Pipeline not fitted. Call fit() first.")

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "unfitted"
        return f"SOMTradingPipeline(status={status}, config={self.config!r})"
