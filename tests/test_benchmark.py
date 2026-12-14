"""Unit tests for executable benchmark strategies."""

import numpy as np
import pytest

from som_algo_trading.backtesting import BacktestEngine, ExecutionConfig
from som_algo_trading.benchmark import BenchmarkConfig, BenchmarkEngine
from som_algo_trading.forecaster import Signal
from som_algo_trading.portfolio import PortfolioConfig


def _som_result(prices, decision_indices, signals=None, config=None):
    prices = np.asarray(prices, dtype=float)
    indices = np.asarray(decision_indices, dtype=int)
    returns = prices[indices + 1] / prices[indices] - 1.0
    if signals is None:
        signals = [Signal.HOLD] * len(returns)
    return BacktestEngine(config or ExecutionConfig()).run(signals, returns)


class TestBenchmarkConfig:
    def test_defaults(self):
        config = BenchmarkConfig()
        assert config.short_window == 20
        assert config.long_window == 50

    @pytest.mark.parametrize("kwargs", [
        {"short_window": 0, "long_window": 50},
        {"short_window": 20, "long_window": 1},
        {"short_window": 50, "long_window": 20},
    ])
    def test_invalid_window_values(self, kwargs):
        with pytest.raises(ValueError):
            BenchmarkConfig(**kwargs)

    def test_non_integer_window_raises(self):
        with pytest.raises(TypeError):
            BenchmarkConfig(short_window=20.5, long_window=50)


class TestBenchmarkSignals:
    def test_buy_and_hold_signals(self):
        signals = BenchmarkEngine.buy_and_hold_signals(4)
        assert signals.tolist() == [Signal.BUY, Signal.HOLD, Signal.HOLD, Signal.HOLD]

    def test_cash_signals(self):
        assert BenchmarkEngine.cash_signals(3).tolist() == [
            Signal.HOLD, Signal.HOLD, Signal.HOLD
        ]

    def test_empty_signal_sequences(self):
        assert len(BenchmarkEngine.buy_and_hold_signals(0)) == 0
        assert len(BenchmarkEngine.cash_signals(0)) == 0

    def test_period_count_validation(self):
        with pytest.raises(TypeError):
            BenchmarkEngine.cash_signals(True)
        with pytest.raises(ValueError):
            BenchmarkEngine.cash_signals(-1)

    def test_moving_average_uses_only_history_to_decision_close(self):
        config = BenchmarkConfig(short_window=2, long_window=3)
        engine = BenchmarkEngine(benchmark_config=config)
        prices = np.array([10.0, 10.0, 10.0, 12.0, 13.0, 1.0])
        indices = np.array([2, 3])

        signals = engine.moving_average_signals(prices, indices)
        # At index 2, both averages are available and equal -> SELL.
        # At index 3, the short average is above the long average -> BUY.
        assert signals.tolist() == [Signal.SELL, Signal.BUY]

        changed_future = prices.copy()
        changed_future[4:] = [1000.0, 2000.0]
        changed_signals = engine.moving_average_signals(changed_future, indices)
        assert changed_signals[0] == signals[0]
        assert changed_signals[1] == signals[1]

    def test_moving_average_holds_until_long_window_available(self):
        engine = BenchmarkEngine(
            benchmark_config=BenchmarkConfig(short_window=2, long_window=4)
        )
        prices = [10.0, 11.0, 12.0, 13.0, 14.0]
        signals = engine.moving_average_signals(prices, [1, 2, 3])
        assert signals.tolist() == [Signal.HOLD, Signal.HOLD, Signal.BUY]

    def test_moving_average_is_long_only_when_executed(self):
        prices = np.array([10, 10, 10, 12, 13, 11, 9, 8, 7], dtype=float)
        indices = np.arange(len(prices) - 1)
        som = _som_result(prices, indices)
        engine = BenchmarkEngine(
            benchmark_config=BenchmarkConfig(short_window=2, long_window=3),
            execution_config=ExecutionConfig(allow_short=True),
        )
        result = engine.run(som, prices, indices)
        ma_positions = result.strategies["moving_average"].backtest_result.positions
        assert np.all(ma_positions >= 0.0)


class TestBenchmarkEngine:
    def test_runs_all_four_strategies_on_same_period(self):
        prices = np.linspace(100.0, 130.0, 80)
        indices = np.arange(50, 79)
        som = _som_result(prices, indices)
        result = BenchmarkEngine().run(som, prices, indices)

        expected = {"som", "buy_and_hold", "moving_average", "cash"}
        assert set(result.strategies) == expected
        assert set(result.signals) == expected
        assert set(result.summary) == expected
        for run in result.strategies.values():
            assert len(run.backtest_result.net_returns) == len(indices)
            assert len(run.portfolio_result.period_returns) == len(indices)
            assert run.portfolio_result.equity_curve.shape == (len(indices) + 1,)

    def test_buy_and_hold_is_invested_after_first_signal(self):
        prices = np.array([100.0, 101.0, 102.0, 103.0, 104.0])
        indices = np.arange(4)
        som = _som_result(prices, indices)
        result = BenchmarkEngine().run(som, prices, indices)
        positions = result.strategies["buy_and_hold"].backtest_result.positions
        assert np.all(positions > 0.0)

    def test_cash_has_zero_returns_and_turnover(self):
        prices = np.array([100.0, 101.0, 99.0, 102.0])
        indices = np.arange(3)
        som = _som_result(prices, indices)
        result = BenchmarkEngine().run(som, prices, indices)
        cash = result.strategies["cash"].backtest_result
        assert np.allclose(cash.net_returns, 0.0)
        assert np.allclose(cash.turnover, 0.0)
        assert result.summary["cash"]["final_equity"] == pytest.approx(100_000.0)

    def test_same_asset_returns_are_used_for_every_strategy(self):
        prices = np.array([100.0, 101.0, 103.0, 102.0, 105.0])
        indices = np.arange(4)
        som = _som_result(prices, indices)
        result = BenchmarkEngine().run(som, prices, indices)
        expected_returns = prices[indices + 1] / prices[indices] - 1.0
        for run in result.strategies.values():
            assert np.allclose(run.backtest_result.asset_returns, expected_returns)

    def test_preserves_existing_som_backtest_result(self):
        prices = np.array([100.0, 101.0, 102.0, 103.0])
        indices = np.arange(3)
        som = _som_result(prices, indices, [Signal.BUY, Signal.HOLD, Signal.SELL])
        result = BenchmarkEngine().run(som, prices, indices)
        assert result.strategies["som"].backtest_result is som

    def test_costs_are_applied_to_executable_benchmarks(self):
        prices = np.array([100.0, 101.0, 102.0, 103.0])
        indices = np.arange(3)
        som = _som_result(prices, indices)
        engine = BenchmarkEngine(
            execution_config=ExecutionConfig(
                transaction_cost_bps=5.0,
                slippage_bps=5.0,
                allow_short=False,
            )
        )
        result = engine.run(som, prices, indices)
        buy_hold = result.strategies["buy_and_hold"].backtest_result
        assert buy_hold.transaction_costs[0] == pytest.approx(0.001)
        assert buy_hold.transaction_costs[1] == pytest.approx(0.0)

    def test_rejects_execution_cost_mismatch_with_som(self):
        prices = np.array([100.0, 101.0, 102.0, 103.0])
        indices = np.arange(3)
        som = _som_result(
            prices,
            indices,
            signals=[Signal.BUY, Signal.HOLD, Signal.HOLD],
            config=ExecutionConfig(
                transaction_cost_bps=5.0,
                slippage_bps=5.0,
            ),
        )
        engine = BenchmarkEngine(
            execution_config=ExecutionConfig(
                transaction_cost_bps=10.0,
                slippage_bps=5.0,
            )
        )
        with pytest.raises(ValueError, match="must match the effective cost rate"):
            engine.run(som, prices, indices)

    def test_rejects_price_return_misalignment(self):
        prices = np.array([100.0, 101.0, 102.0, 103.0])
        indices = np.arange(3)
        som = _som_result(prices, indices)
        altered_prices = prices.copy()
        altered_prices[-1] = 110.0
        with pytest.raises(ValueError, match="do not reproduce"):
            BenchmarkEngine().run(som, altered_prices, indices)

    def test_rejects_mismatched_index_length(self):
        prices = np.array([100.0, 101.0, 102.0, 103.0])
        indices = np.arange(3)
        som = _som_result(prices, indices)
        with pytest.raises(ValueError, match="match the number"):
            BenchmarkEngine().run(som, prices, [0, 1])

    def test_rejects_invalid_decision_indices(self):
        prices = np.array([100.0, 101.0, 102.0, 103.0])
        som = _som_result(prices, [0, 1, 2])
        with pytest.raises(ValueError, match="strictly increasing"):
            BenchmarkEngine().run(som, prices, [0, 2, 1])

    def test_rejects_non_integer_decision_indices(self):
        prices = np.array([100.0, 101.0, 102.0, 103.0])
        som = _som_result(prices, [0, 1, 2])
        with pytest.raises(TypeError, match="integers"):
            BenchmarkEngine().run(som, prices, [0.0, 1.0, 2.0])

    def test_rejects_invalid_prices(self):
        prices = np.array([100.0, 101.0, 102.0, 103.0])
        som = _som_result(prices, [0, 1, 2])
        with pytest.raises(ValueError, match="strictly positive"):
            BenchmarkEngine().run(som, [100.0, 101.0, 0.0, 103.0, 104.0], [0, 1, 2])

    def test_constructor_rejects_empty_config_dict(self):
        with pytest.raises(TypeError, match="benchmark_config"):
            BenchmarkEngine(benchmark_config={})


    def test_uses_same_initial_capital_for_all_portfolios(self):
        prices = np.array([100.0, 101.0, 102.0, 103.0])
        indices = np.arange(3)
        som = _som_result(
            prices,
            indices,
            config=ExecutionConfig(initial_capital=250_000.0),
        )
        result = BenchmarkEngine().run(som, prices, indices)
        for run in result.strategies.values():
            assert run.portfolio_result.initial_capital == pytest.approx(250_000.0)
            assert run.portfolio_result.final_equity >= 0.0

    def test_explicit_portfolio_initial_capital_applies_to_every_strategy(self):
        prices = np.array([100.0, 101.0, 102.0, 103.0])
        indices = np.arange(3)
        som = _som_result(prices, indices)
        engine = BenchmarkEngine(
            portfolio_config=PortfolioConfig(initial_capital=500_000.0)
        )
        result = engine.run(som, prices, indices)
        for run in result.strategies.values():
            assert run.portfolio_result.initial_capital == pytest.approx(500_000.0)

    def test_summary_contains_comparable_metrics(self):
        prices = np.linspace(100.0, 120.0, 70)
        indices = np.arange(50, 69)
        som = _som_result(prices, indices)
        result = BenchmarkEngine().run(som, prices, indices)
        expected = {
            "total_return", "cagr", "annualised_volatility", "sharpe_ratio",
            "sortino_ratio", "max_drawdown", "calmar_ratio", "total_turnover",
            "n_trades", "total_transaction_costs", "final_equity",
        }
        assert expected.issubset(result.summary["som"])
