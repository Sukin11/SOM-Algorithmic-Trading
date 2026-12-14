"""Integration tests for SOMTradingPipeline."""

import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from som_algo_trading.pipeline import SOMTradingPipeline
from som_algo_trading.config import TradingConfig
from som_algo_trading.forecaster import Signal
from som_algo_trading.backtesting import ExecutionConfig
from som_algo_trading.portfolio import PortfolioConfig
from som_algo_trading.evaluation import EvaluationConfig
from som_algo_trading.pipeline import StrategyBacktestResult
from som_algo_trading.benchmark import BenchmarkConfig, BenchmarkComparisonResult
from som_algo_trading.utils import generate_synthetic_prices, generate_regime_prices


@pytest.fixture(scope="module")
def fitted_pipeline():
    prices = generate_regime_prices(n_days=800, random_state=42)
    cfg = TradingConfig(
        window_size=20,
        grid_rows=5,
        grid_cols=5,
        num_iterations=300,
        min_cluster_samples=5,   # small for test speed
        random_state=42,
    )
    pipe = SOMTradingPipeline(cfg)
    pipe.fit(prices)
    return pipe, prices


class TestSOMTradingPipeline:

    def test_is_fitted(self, fitted_pipeline):
        pipe, _ = fitted_pipeline
        assert pipe.is_fitted

    def test_predict_returns_forecast_result(self, fitted_pipeline):
        pipe, prices = fitted_pipeline
        result = pipe.predict(prices[-30:])
        assert result.signal in (Signal.BUY, Signal.SELL, Signal.HOLD)

    def test_predict_signal_is_string(self, fitted_pipeline):
        pipe, prices = fitted_pipeline
        result = pipe.predict(prices[-30:])
        assert isinstance(result.signal, str)

    def test_backtest_keys(self, fitted_pipeline):
        pipe, _ = fitted_pipeline
        bt = pipe.backtest()
        for key in ("signals", "actual_returns", "accuracy",
                    "buy_win_rate", "sell_win_rate", "n_buy", "n_sell",
                    "n_hold", "n_halted"):
            assert key in bt

    def test_backtest_signal_counts_add_up(self, fitted_pipeline):
        pipe, _ = fitted_pipeline
        bt = pipe.backtest()
        total = bt["n_buy"] + bt["n_sell"] + bt["n_hold"]
        assert total == len(bt["signals"])

    def test_backtest_strategy_returns_structured_results(self, fitted_pipeline):
        pipe, _ = fitted_pipeline
        result = pipe.backtest_strategy()

        assert isinstance(result, StrategyBacktestResult)
        assert result.backtest_result.asset_returns.tolist() == pytest.approx(
            pipe.y_test.tolist()
        )
        expected_signals = [
            str(getattr(item.signal, "value", item.signal))
            for item in result.signal_diagnostics["signals"]
        ]
        assert np.asarray(result.backtest_result.signals).tolist() == expected_signals
        assert len(result.backtest_result.signals) == len(pipe.y_test)
        assert len(result.portfolio_result.period_returns) == len(pipe.y_test)
        assert "sharpe_ratio" in result.evaluation_result.strategy_metrics
        assert set(result.evaluation_result.benchmarks) == {
            "buy_and_hold", "cash"
        }

    def test_compare_strategies_returns_all_four_strategies(self, fitted_pipeline):
        pipe, _ = fitted_pipeline
        result = pipe.compare_strategies()

        assert isinstance(result, BenchmarkComparisonResult)
        expected = {"som", "buy_and_hold", "moving_average", "cash"}
        assert set(result.strategies) == expected
        assert set(result.signals) == expected
        assert set(result.summary) == expected

        for strategy_run in result.strategies.values():
            assert len(strategy_run.backtest_result.asset_returns) == len(pipe.y_test)
            assert len(strategy_run.portfolio_result.period_returns) == len(pipe.y_test)
            assert len(strategy_run.portfolio_result.equity_curve) == len(pipe.y_test) + 1

        assert result.strategies["som"].backtest_result.asset_returns.tolist() == pytest.approx(
            pipe.y_test.tolist()
        )

    def test_compare_strategies_uses_original_price_history_and_aligned_indices(
        self, fitted_pipeline
    ):
        pipe, prices = fitted_pipeline
        assert pipe._benchmark_price_history.tolist() == pytest.approx(prices.tolist())
        implied_returns = (
            prices[pipe._test_decision_indices + 1]
            / prices[pipe._test_decision_indices]
            - 1.0
        )
        assert implied_returns.tolist() == pytest.approx(pipe.y_test.tolist())

    def test_compare_strategies_accepts_benchmark_config(self, fitted_pipeline):
        pipe, _ = fitted_pipeline
        result = pipe.compare_strategies(
            benchmark_config=BenchmarkConfig(short_window=5, long_window=15)
        )
        assert set(result.strategies) == {
            "som", "buy_and_hold", "moving_average", "cash"
        }

    def test_compare_strategies_rejects_invalid_benchmark_config(self, fitted_pipeline):
        pipe, _ = fitted_pipeline
        with pytest.raises(TypeError, match="benchmark_config"):
            pipe.compare_strategies(benchmark_config={})

    def test_compare_strategies_requires_original_holdout_prices(self, fitted_pipeline):
        pipe, _ = fitted_pipeline
        original = pipe._benchmark_price_history
        try:
            pipe._benchmark_price_history = None
            with pytest.raises(RuntimeError, match="No holdout price/test data"):
                pipe.compare_strategies()
        finally:
            pipe._benchmark_price_history = original

    def test_backtest_strategy_preserves_signal_diagnostics(self, fitted_pipeline):
        pipe, _ = fitted_pipeline
        original = pipe.backtest()
        result = pipe.backtest_strategy()

        assert result.signal_diagnostics["n_buy"] == original["n_buy"]
        assert result.signal_diagnostics["n_sell"] == original["n_sell"]
        assert result.signal_diagnostics["n_hold"] == original["n_hold"]
        assert [
            item.signal for item in result.signal_diagnostics["signals"]
        ] == [item.signal for item in original["signals"]]

    def test_backtest_strategy_accepts_component_configs(self, fitted_pipeline):
        pipe, _ = fitted_pipeline
        result = pipe.backtest_strategy(
            execution_config=ExecutionConfig(
                initial_capital=50_000,
                transaction_cost_bps=2,
                slippage_bps=3,
            ),
            portfolio_config=PortfolioConfig(initial_capital=25_000),
            evaluation_config=EvaluationConfig(periods_per_year=12),
        )

        assert result.backtest_result.initial_capital == 50_000
        assert result.portfolio_result.initial_capital == 25_000
        assert result.evaluation_result.strategy_metrics["n_periods"] == len(
            pipe.y_test
        )

    def test_backtest_strategy_rejects_invalid_config_types(self, fitted_pipeline):
        pipe, _ = fitted_pipeline
        with pytest.raises(TypeError, match="execution_config"):
            pipe.backtest_strategy(execution_config={})

    def test_backtest_strategy_requires_test_data(self, fitted_pipeline):
        pipe, _ = fitted_pipeline
        original_x_test, original_y_test = pipe.X_test, pipe.y_test
        try:
            pipe.X_test = None
            pipe.y_test = None
            with pytest.raises(RuntimeError, match="No test data"):
                pipe.backtest_strategy()
        finally:
            pipe.X_test, pipe.y_test = original_x_test, original_y_test

    def test_save_load(self, fitted_pipeline, tmp_path):
        pipe, prices = fitted_pipeline
        pipe.save(tmp_path / "model")
        loaded = SOMTradingPipeline.load(tmp_path / "model")
        assert loaded.is_fitted
        result = loaded.predict(prices[-30:])
        assert result.signal in (Signal.BUY, Signal.SELL, Signal.HOLD)
        # Test windows are intentionally not persisted with the model.
        with pytest.raises(RuntimeError, match="No test data"):
            loaded.backtest_strategy()

    def test_unfitted_predict_raises(self):
        pipe = SOMTradingPipeline()
        with pytest.raises(RuntimeError):
            pipe.predict(np.random.rand(50))


class TestTradingConfig:

    def test_recommend_grid(self):
        rows, cols = TradingConfig.recommend_grid(n_windows=500)
        assert rows >= 2 and cols >= 2

    def test_validate_bad_window(self):
        cfg = TradingConfig(window_size=1)
        with pytest.raises(ValueError):
            cfg.validate()

    def test_validate_bad_lr(self):
        cfg = TradingConfig(learning_rate=1.5)
        with pytest.raises(ValueError):
            cfg.validate()


def test_pipeline_rejects_invalid_config_type():
    with pytest.raises(TypeError, match="TradingConfig"):
        SOMTradingPipeline({})
