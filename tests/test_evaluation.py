"""Tests for strategy evaluation and benchmark diagnostics."""

import numpy as np
import pytest

from som_algo_trading.backtesting import BacktestEngine, ExecutionConfig
from som_algo_trading.evaluation import EvaluationConfig, StrategyEvaluator


def run_bt(signals, returns, **kwargs):
    return BacktestEngine(
        ExecutionConfig(transaction_cost_bps=0, slippage_bps=0, **kwargs)
    ).run(signals, returns)


class TestStrategyEvaluator:
    def test_returns_structured_evaluation_result(self):
        result = StrategyEvaluator().run(
            run_bt(["BUY", "HOLD", "SELL"], [0.01, 0.02, -0.01])
        )
        assert set(result.benchmarks) == {"buy_and_hold", "cash"}
        assert "sharpe_ratio" in result.strategy_metrics
        assert "n_trades" in result.trading_metrics

    def test_buy_and_hold_benchmark_uses_asset_returns(self):
        result = StrategyEvaluator().run(
            run_bt(["HOLD", "HOLD"], [0.10, -0.05])
        )
        assert result.benchmarks["buy_and_hold"]["total_return"] == pytest.approx(0.045)

    def test_cash_benchmark_has_zero_return(self):
        result = StrategyEvaluator().run(
            run_bt(["BUY", "HOLD"], [0.10, -0.05])
        )
        assert result.benchmarks["cash"]["total_return"] == pytest.approx(0.0)
        assert result.benchmark_equity_curves["cash"].tolist() == [1.0, 1.0, 1.0]

    def test_long_trade_held_across_multiple_periods_is_one_trade(self):
        result = StrategyEvaluator().run(
            run_bt(
                ["BUY", "HOLD", "HOLD", "SELL"],
                [0.01, 0.02, -0.01, 0.0],
                allow_short=False,
            )
        )
        assert result.trading_metrics["n_trades"] == 1
        assert result.trade_directions.tolist() == ["LONG"]
        assert result.trade_status.tolist() == ["CLOSED"]

    def test_reversal_closes_one_trade_and_opens_another(self):
        result = StrategyEvaluator().run(
            run_bt(["BUY", "SELL", "HOLD"], [0.01, -0.02, 0.01])
        )
        assert result.trading_metrics["n_trades"] == 2
        assert result.trade_directions.tolist() == ["LONG", "SHORT"]
        assert result.trade_status.tolist() == ["REVERSED", "OPEN_AT_END"]

    def test_flat_period_closes_trade(self):
        bt = run_bt(["BUY", "SELL"], [0.01, -0.02], allow_short=False)
        result = StrategyEvaluator().run(bt)
        assert result.trading_metrics["n_trades"] == 1
        assert result.trade_status.tolist() == ["CLOSED"]

    def test_trade_return_compounds_period_returns(self):
        result = StrategyEvaluator().run(
            run_bt(["BUY", "HOLD", "SELL"], [0.10, 0.10, 0.0])
        )
        assert result.trade_returns[0] == pytest.approx(0.21)

    def test_open_position_is_marked_open_at_end(self):
        result = StrategyEvaluator().run(run_bt(["BUY"], [0.02]))
        assert result.trading_metrics["n_open_trades"] == 1
        assert result.trading_metrics["n_closed_trades"] == 0
        assert result.trade_status.tolist() == ["OPEN_AT_END"]

    def test_win_rate_and_profit_factor(self):
        result = StrategyEvaluator().run(
            run_bt(["BUY", "SELL", "BUY", "SELL"], [0.02, 0.01, -0.02, 0.01])
        )
        # The sequence produces one winning long and three losing episodes:
        # SELL opens a short in the default long-short execution model.
        assert result.trading_metrics["win_rate"] == pytest.approx(0.25)
        assert result.trading_metrics["profit_factor"] > 0.0

    def test_exposure_metrics(self):
        result = StrategyEvaluator().run(
            run_bt(["BUY", "HOLD", "SELL", "HOLD"], [0.01] * 4)
        )
        assert result.trading_metrics["exposure"] == pytest.approx(1.0)
        assert result.trading_metrics["long_exposure"] == pytest.approx(0.5)
        assert result.trading_metrics["short_exposure"] == pytest.approx(0.5)

    def test_fractional_position_affects_average_absolute_position(self):
        result = StrategyEvaluator().run(
            run_bt(["BUY", "HOLD"], [0.01, 0.01], position_size=0.5)
        )
        drifted_weight = 0.5 * 1.01 / 1.005
        assert result.trading_metrics["average_absolute_position"] == pytest.approx(
            (0.5 + drifted_weight) / 2
        )

    def test_total_turnover_and_costs_reported(self):
        bt = BacktestEngine(
            ExecutionConfig(transaction_cost_bps=5, slippage_bps=5)
        ).run(["BUY", "SELL"], [0.01, -0.01])
        result = StrategyEvaluator().run(bt)
        drifted_long_weight = 1.01 / 1.009
        expected_turnover = 1.0 + (1.0 + drifted_long_weight)
        assert result.trading_metrics["total_turnover"] == pytest.approx(
            expected_turnover
        )
        assert result.trading_metrics["total_transaction_costs_return"] == pytest.approx(
            expected_turnover * 0.001
        )

    def test_max_drawdown_and_duration(self):
        result = StrategyEvaluator().run(
            run_bt(["BUY"] * 4, [0.10, -0.10, -0.10, 0.10])
        )
        assert result.strategy_metrics["max_drawdown"] < 0
        assert result.strategy_metrics["max_drawdown_duration"] >= 1

    def test_exit_cost_is_attributed_to_closing_trade(self):
        bt = BacktestEngine(
            ExecutionConfig(
                transaction_cost_bps=5,
                slippage_bps=5,
                allow_short=False,
            )
        ).run(["BUY", "SELL"], [0.01, -0.02])
        result = StrategyEvaluator().run(bt)

        expected_trade_return = np.prod(1.0 + bt.net_returns) - 1.0
        assert result.trade_returns[0] == pytest.approx(expected_trade_return)
        assert result.trade_status.tolist() == ["CLOSED"]

    def test_reversal_cost_is_split_between_closing_and_opening_trades(self):
        bt = BacktestEngine(
            ExecutionConfig(transaction_cost_bps=5, slippage_bps=5)
        ).run(["BUY", "SELL"], [0.01, -0.02])
        result = StrategyEvaluator().run(bt)

        drifted_long_weight = 1.01 / (1.01 - 0.001)
        reversal_turnover = drifted_long_weight + 1.0
        reversal_cost = reversal_turnover * 0.001
        closing_cost = reversal_cost * drifted_long_weight / reversal_turnover
        opening_cost = reversal_cost - closing_cost

        expected_long = (1.0 + bt.net_returns[0]) * (1.0 - closing_cost) - 1.0
        expected_short = bt.gross_returns[1] - opening_cost
        assert result.trade_returns.tolist() == pytest.approx(
            [expected_long, expected_short]
        )

    def test_final_liquidation_marks_trade_closed(self):
        bt = run_bt(["BUY"], [0.02], liquidate_at_end=True)
        result = StrategyEvaluator().run(bt)

        assert bt.final_position == pytest.approx(0.0)
        assert result.trade_status.tolist() == ["LIQUIDATED"]
        assert result.trading_metrics["n_closed_trades"] == 1
        assert result.trading_metrics["n_open_trades"] == 0

    def test_final_liquidation_cost_is_included_in_trade_return(self):
        bt = BacktestEngine(
            ExecutionConfig(
                transaction_cost_bps=5,
                slippage_bps=5,
                liquidate_at_end=True,
            )
        ).run(["BUY"], [0.02])
        result = StrategyEvaluator().run(bt)

        assert result.trade_status.tolist() == ["LIQUIDATED"]
        assert result.trade_returns[0] == pytest.approx(bt.net_returns[0])

    def test_unfinished_drawdown_is_not_counted_as_recovery(self):
        drawdown = np.array([0.0, -0.10, -0.05, 0.0, -0.02, -0.01])
        assert StrategyEvaluator._drawdown_durations(drawdown) == (2, 3)

    def test_strategy_metrics_include_sortino_and_calmar(self):
        result = StrategyEvaluator().run(
            run_bt(["BUY"] * 4, [0.01, -0.01, 0.02, -0.005])
        )
        assert "sortino_ratio" in result.strategy_metrics
        assert "calmar_ratio" in result.strategy_metrics

    def test_empty_backtest_is_supported(self):
        result = StrategyEvaluator().run(run_bt([], []))
        assert result.strategy_metrics["n_periods"] == 0
        assert result.trading_metrics["n_trades"] == 0
        assert result.trade_returns.size == 0

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_nonfinite_arrays_are_rejected(self, bad):
        bt = run_bt(["BUY"], [0.01])
        bt.net_returns[0] = bad
        with pytest.raises(ValueError, match="net_returns"):
            StrategyEvaluator().run(bt)

    def test_mismatched_result_arrays_are_rejected(self):
        bt = run_bt(["BUY", "HOLD"], [0.01, 0.02])
        bt.turnover = bt.turnover[:1]
        with pytest.raises(ValueError, match="equal lengths"):
            StrategyEvaluator().run(bt)

    def test_returns_below_minus_one_are_rejected(self):
        bt = run_bt(["BUY"], [0.01])
        bt.net_returns[0] = -1.0
        with pytest.raises(ValueError, match="greater than -1"):
            StrategyEvaluator().run(bt)

    def test_invalid_result_type_is_rejected(self):
        with pytest.raises(TypeError):
            StrategyEvaluator().run({"returns": [0.01]})


class TestEvaluationConfig:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"periods_per_year": 0},
            {"periods_per_year": 2.5},
            {"annual_risk_free_rate": -1.0},
            {"annual_risk_free_rate": np.inf},
        ],
    )
    def test_invalid_config_is_rejected(self, kwargs):
        with pytest.raises(ValueError):
            EvaluationConfig(**kwargs)
