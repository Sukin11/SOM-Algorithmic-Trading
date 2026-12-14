"""Unit tests for the target-weight SOM trading execution engine."""

import numpy as np
import pytest

from som_algo_trading.backtesting import (
    BacktestEngine,
    ExecutionConfig,
)
from som_algo_trading.forecaster import ForecastResult, Signal


def make_forecast(signal):
    return ForecastResult(
        signal=signal,
        bmu=(0, 0),
        n_matches=30,
        expected_return=0.01,
        win_rate=0.65,
        reason="test forecast",
    )


class TestBacktestEngine:
    def test_buy_opens_long_position(self):
        result = BacktestEngine().run(["BUY"], [0.02])
        assert result.positions.tolist() == [1.0]
        assert result.gross_returns.tolist() == pytest.approx([0.02])

    def test_sell_opens_short_position(self):
        result = BacktestEngine().run(["SELL"], [-0.03])
        assert result.positions.tolist() == [-1.0]
        assert result.gross_returns.tolist() == pytest.approx([0.03])

    def test_hold_preserves_position_when_no_price_change(self):
        result = BacktestEngine(
            ExecutionConfig(transaction_cost_bps=0, slippage_bps=0)
        ).run(
            ["BUY", "HOLD", "HOLD", "SELL", "HOLD"],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        )
        assert result.positions.tolist() == [1.0, 1.0, 1.0, -1.0, -1.0]

    def test_reversal_turnover_is_two_without_drift(self):
        result = BacktestEngine(
            ExecutionConfig(transaction_cost_bps=0, slippage_bps=0)
        ).run(["BUY", "SELL"], [0.0, 0.0])
        assert result.turnover.tolist() == [1.0, 2.0]

    def test_transaction_cost_and_slippage_are_deducted(self):
        cfg = ExecutionConfig(transaction_cost_bps=5, slippage_bps=5)
        result = BacktestEngine(cfg).run(["BUY", "HOLD"], [0.01, 0.01])
        assert result.transaction_costs.tolist() == pytest.approx([0.001, 0.0])
        drifted_weight = 1.01 / 1.009
        assert result.positions[1] == pytest.approx(drifted_weight)
        assert result.net_returns.tolist() == pytest.approx(
            [0.009, drifted_weight * 0.01]
        )

    def test_initial_entry_incurs_cost(self):
        cfg = ExecutionConfig(transaction_cost_bps=10, slippage_bps=0)
        result = BacktestEngine(cfg).run(["BUY"], [0.0])
        assert result.turnover[0] == pytest.approx(1.0)
        assert result.transaction_costs[0] == pytest.approx(0.001)

    def test_no_trading_activity_has_zero_turnover_and_cost(self):
        result = BacktestEngine().run(["HOLD", "HOLD"], [0.01, -0.01])
        assert np.all(result.positions == 0.0)
        assert np.all(result.turnover == 0.0)
        assert np.all(result.transaction_costs == 0.0)
        assert np.all(result.net_returns == 0.0)

    def test_short_selling_disabled_sell_closes_long(self):
        cfg = ExecutionConfig(allow_short=False, transaction_cost_bps=0, slippage_bps=0)
        result = BacktestEngine(cfg).run(
            ["BUY", "SELL", "SELL"], [0.01, -0.01, 0.02]
        )
        assert result.positions.tolist() == [1.0, 0.0, 0.0]
        assert result.turnover.tolist() == pytest.approx([1.0, 1.0, 0.0])

    def test_fractional_target_weight_rebalances_from_drifted_weight(self):
        cfg = ExecutionConfig(
            position_size=0.5, transaction_cost_bps=0, slippage_bps=0
        )
        result = BacktestEngine(cfg).run(["BUY", "BUY"], [0.20, 0.0])
        drifted_weight = 0.5 * 1.20 / 1.10
        assert result.positions.tolist() == pytest.approx([0.5, 0.5])
        assert result.turnover.tolist() == pytest.approx(
            [0.5, abs(0.5 - drifted_weight)]
        )

    def test_hold_retains_drifted_weight_without_rebalancing(self):
        cfg = ExecutionConfig(
            position_size=0.5, transaction_cost_bps=0, slippage_bps=0
        )
        result = BacktestEngine(cfg).run(["BUY", "HOLD"], [0.20, 0.0])
        drifted_weight = 0.5 * 1.20 / 1.10
        assert result.positions.tolist() == pytest.approx([0.5, drifted_weight])
        assert result.turnover.tolist() == pytest.approx([0.5, 0.0])
        assert result.final_position == pytest.approx(drifted_weight)

    def test_reversal_turnover_uses_actual_drifted_weight(self):
        cfg = ExecutionConfig(
            position_size=0.5, transaction_cost_bps=0, slippage_bps=0
        )
        result = BacktestEngine(cfg).run(["BUY", "SELL"], [0.20, 0.0])
        drifted_weight = 0.5 * 1.20 / 1.10
        assert result.turnover[1] == pytest.approx(0.5 + drifted_weight)

    def test_short_position_weight_drifts_with_market(self):
        cfg = ExecutionConfig(
            position_size=0.5, transaction_cost_bps=0, slippage_bps=0
        )
        result = BacktestEngine(cfg).run(["SELL", "HOLD"], [0.20, 0.0])
        expected_weight = -0.5 * 1.20 / 0.90
        assert result.positions[1] == pytest.approx(expected_weight)

    def test_final_liquidation_charges_marked_to_market_exit_cost(self):
        cfg = ExecutionConfig(
            transaction_cost_bps=10,
            slippage_bps=0,
            liquidate_at_end=True,
        )
        result = BacktestEngine(cfg).run(["BUY"], [0.01])
        expected_turnover = 1.0 + 1.01
        assert result.positions.tolist() == [1.0]
        assert result.turnover.tolist() == pytest.approx([expected_turnover])
        assert result.transaction_costs.tolist() == pytest.approx(
            [expected_turnover * 0.001]
        )
        assert result.final_position == 0.0

    def test_forecast_result_objects_are_supported(self):
        result = BacktestEngine().run(
            [make_forecast(Signal.BUY), make_forecast(Signal.HOLD)],
            [0.01, 0.02],
        )
        assert result.positions[0] == 1.0
        assert result.positions[1] == pytest.approx(1.01 / 1.009)

    def test_anomaly_flags_are_preserved_and_hold_maintains_position(self):
        result = BacktestEngine(
            ExecutionConfig(transaction_cost_bps=0, slippage_bps=0)
        ).run(
            ["BUY", "HOLD"],
            [0.0, -0.01],
            anomaly_flags=[False, True],
        )
        assert result.anomaly_flags.tolist() == [False, True]
        assert result.positions.tolist() == [1.0, 1.0]

    def test_timestamps_are_preserved(self):
        dates = np.array(["2025-01-01", "2025-01-02"], dtype="datetime64[D]")
        result = BacktestEngine().run(
            ["BUY", "HOLD"], [0.01, 0.02], timestamps=dates
        )
        assert np.array_equal(result.timestamps, dates)

    def test_empty_input_has_zero_final_position(self):
        result = BacktestEngine().run([], [])
        assert result.positions.size == 0
        assert result.final_position == 0.0

    @pytest.mark.parametrize(
        "signals,returns",
        [
            (["BUY"], [0.01, 0.02]),
            (["INVALID"], [0.01]),
            (["BUY"], [np.nan]),
            (["BUY"], [np.inf]),
            (["BUY"], [-1.01]),
            (["BUY"], [[0.01]]),
        ],
    )
    def test_invalid_inputs_are_rejected(self, signals, returns):
        with pytest.raises(ValueError):
            BacktestEngine().run(signals, returns)

    def test_insolvent_portfolio_is_rejected(self):
        cfg = ExecutionConfig(transaction_cost_bps=0, slippage_bps=0)
        with pytest.raises(ValueError, match="insolvent"):
            BacktestEngine(cfg).run(["BUY"], [-1.0])

    def test_timestamp_length_must_match(self):
        with pytest.raises(ValueError, match="timestamps"):
            BacktestEngine().run(["BUY", "HOLD"], [0.01, 0.02], ["day-1"])

    def test_anomaly_flags_must_be_boolean(self):
        with pytest.raises(ValueError, match="boolean"):
            BacktestEngine().run(["BUY"], [0.01], anomaly_flags=[1])


class TestExecutionConfig:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"initial_capital": 0},
            {"position_size": 0},
            {"position_size": 1.1},
            {"transaction_cost_bps": -1},
            {"slippage_bps": -1},
            {"initial_capital": np.nan},
            {"position_size": np.inf},
        ],
    )
    def test_invalid_configuration_is_rejected(self, kwargs):
        with pytest.raises(ValueError):
            ExecutionConfig(**kwargs)

    def test_invalid_boolean_configuration_is_rejected(self):
        with pytest.raises(ValueError):
            ExecutionConfig(allow_short="yes")


def test_backtest_engine_rejects_invalid_config_type():
    with pytest.raises(TypeError, match="ExecutionConfig"):
        BacktestEngine({})
