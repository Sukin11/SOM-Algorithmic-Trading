"""Tests for portfolio accounting and performance evaluation."""

import numpy as np
import pytest

from som_algo_trading.backtesting import BacktestEngine, ExecutionConfig
from som_algo_trading.portfolio import (
    PortfolioConfig,
    PortfolioEngine,
    PortfolioResult,
)


def make_backtest(signals, returns, **execution_kwargs):
    config = ExecutionConfig(**execution_kwargs)
    return BacktestEngine(config).run(signals, returns)


class TestPortfolioEngine:
    def test_compounds_net_returns(self):
        bt = make_backtest(
            ["BUY", "HOLD", "HOLD"],
            [0.10, 0.10, -0.10],
            transaction_cost_bps=0,
            slippage_bps=0,
        )
        result = PortfolioEngine().run(bt)
        expected = 100_000 * 1.10 * 1.10 * 0.90
        assert result.final_equity == pytest.approx(expected)
        assert len(result.equity_curve) == 4

    def test_equity_curve_includes_initial_capital(self):
        bt = make_backtest(["BUY"], [0.01], transaction_cost_bps=0, slippage_bps=0)
        result = PortfolioEngine().run(bt)
        assert result.equity_curve[0] == 100_000
        assert result.equity_curve[-1] == pytest.approx(101_000)

    def test_transaction_costs_are_converted_to_money(self):
        bt = make_backtest(
            ["BUY", "HOLD"],
            [0.01, 0.01],
            transaction_cost_bps=5,
            slippage_bps=5,
        )
        result = PortfolioEngine().run(bt)
        assert result.transaction_cost_amounts[0] == pytest.approx(100.0)
        assert result.transaction_cost_amounts[1] == pytest.approx(0.0)
        assert result.total_transaction_costs == pytest.approx(100.0)

    def test_cost_amounts_use_each_period_beginning_equity(self):
        bt = make_backtest(
            ["BUY", "SELL"],
            [0.10, -0.02],
            transaction_cost_bps=5,
            slippage_bps=5,
        )
        result = PortfolioEngine().run(bt)

        expected_cost_amounts = result.equity_curve[:-1] * bt.transaction_costs
        assert result.transaction_cost_amounts == pytest.approx(
            expected_cost_amounts
        )
        assert result.total_transaction_costs == pytest.approx(
            np.sum(expected_cost_amounts)
        )

    def test_final_liquidation_cost_is_included_in_money_costs(self):
        bt = make_backtest(
            ["BUY"],
            [0.10],
            transaction_cost_bps=5,
            slippage_bps=5,
            liquidate_at_end=True,
        )
        result = PortfolioEngine().run(bt)

        assert bt.final_position == 0.0
        assert bt.turnover[0] > 1.0  # entry plus marked-to-market exit
        assert result.transaction_cost_amounts[0] == pytest.approx(
            result.initial_capital * bt.transaction_costs[0]
        )

    def test_timestamps_must_match_backtest_periods(self):
        bt = make_backtest(
            ["BUY", "HOLD"],
            [0.01, 0.02],
            transaction_cost_bps=0,
            slippage_bps=0,
        )
        bt.timestamps = np.array(["2025-01-01"])
        with pytest.raises(ValueError, match="timestamps"):
            PortfolioEngine().run(bt)

    def test_timestamps_must_be_one_dimensional(self):
        bt = make_backtest(
            ["BUY", "HOLD"],
            [0.01, 0.02],
            transaction_cost_bps=0,
            slippage_bps=0,
        )
        bt.timestamps = np.array([["2025-01-01", "2025-01-02"]])
        with pytest.raises(ValueError, match="timestamps"):
            PortfolioEngine().run(bt)

    def test_custom_initial_capital_override(self):
        bt = make_backtest(["BUY"], [0.01], transaction_cost_bps=0, slippage_bps=0)
        result = PortfolioEngine(PortfolioConfig(initial_capital=50_000)).run(bt)
        assert result.initial_capital == 50_000
        assert result.final_equity == pytest.approx(50_500)

    def test_initial_capital_defaults_to_backtest_config(self):
        bt = make_backtest(
            ["BUY"], [0.01], initial_capital=25_000,
            transaction_cost_bps=0, slippage_bps=0,
        )
        result = PortfolioEngine().run(bt)
        assert result.initial_capital == 25_000
        assert result.final_equity == pytest.approx(25_250)

    def test_hold_periods_are_retained(self):
        bt = make_backtest(
            ["HOLD", "HOLD", "BUY", "HOLD"],
            [0.05, -0.03, 0.02, 0.01],
            transaction_cost_bps=0,
            slippage_bps=0,
        )
        result = PortfolioEngine().run(bt)
        assert len(result.period_returns) == 4
        assert result.period_returns.tolist() == pytest.approx([0, 0, 0.02, 0.01])

    def test_zero_trading_produces_flat_equity(self):
        bt = make_backtest(["HOLD"] * 4, [0.01, -0.02, 0.03, 0.01])
        result = PortfolioEngine().run(bt)
        assert np.all(result.equity_curve == 100_000)
        assert result.total_return == pytest.approx(0.0)
        assert result.metrics["max_drawdown"] == pytest.approx(0.0)

    def test_drawdown_includes_initial_capital_peak(self):
        bt = make_backtest(
            ["BUY", "HOLD"], [0.10, -0.20],
            transaction_cost_bps=0, slippage_bps=0,
        )
        result = PortfolioEngine().run(bt)
        assert result.metrics["max_drawdown"] == pytest.approx(-0.20)
        assert result.drawdown_curve.tolist() == pytest.approx([0.0, 0.0, -0.20])

    def test_metrics_have_expected_keys(self):
        bt = make_backtest(
            ["BUY"] * 4, [0.01, -0.005, 0.02, 0.01],
            transaction_cost_bps=0, slippage_bps=0,
        )
        metrics = PortfolioEngine().run(bt).metrics
        assert set(metrics) == {
            "n_periods", "total_return", "cagr",
            "annualised_volatility", "sharpe_ratio",
            "max_drawdown", "calmar_ratio",
            "total_transaction_costs", "final_equity",
        }

    def test_timestamps_are_preserved(self):
        dates = np.array(["2025-01-01", "2025-01-02"], dtype="datetime64[D]")
        bt = BacktestEngine(
            ExecutionConfig(transaction_cost_bps=0, slippage_bps=0)
        ).run(["BUY", "HOLD"], [0.01, 0.02], timestamps=dates)
        result = PortfolioEngine().run(bt)
        assert np.array_equal(result.timestamps, dates)

    def test_empty_backtest_is_supported(self):
        bt = make_backtest([], [])
        result = PortfolioEngine().run(bt)
        assert result.equity_curve.tolist() == [100_000.0]
        assert result.metrics["n_periods"] == 0
        assert result.metrics["max_drawdown"] == 0.0
        assert np.isnan(result.metrics["cagr"])

    def test_risk_free_rate_affects_sharpe(self):
        bt = make_backtest(
            ["BUY"] * 4, [0.01, 0.02, 0.015, 0.025],
            transaction_cost_bps=0, slippage_bps=0,
        )
        zero_rf = PortfolioEngine(
            PortfolioConfig(periods_per_year=4, annual_risk_free_rate=0.0)
        ).run(bt)
        positive_rf = PortfolioEngine(
            PortfolioConfig(periods_per_year=4, annual_risk_free_rate=0.04)
        ).run(bt)
        assert positive_rf.metrics["sharpe_ratio"] < zero_rf.metrics["sharpe_ratio"]

    @pytest.mark.parametrize("bad_return", [-1.0, -1.01, np.nan, np.inf])
    def test_invalid_net_returns_are_rejected(self, bad_return):
        bt = make_backtest(["BUY"], [0.01], transaction_cost_bps=0, slippage_bps=0)
        bt.net_returns[0] = bad_return
        with pytest.raises(ValueError, match="net_returns"):
            PortfolioEngine().run(bt)

    def test_invalid_costs_are_rejected(self):
        bt = make_backtest(["BUY"], [0.01], transaction_cost_bps=0, slippage_bps=0)
        bt.transaction_costs[0] = -0.01
        with pytest.raises(ValueError, match="transaction_costs"):
            PortfolioEngine().run(bt)

    def test_invalid_backtest_initial_capital_is_rejected(self):
        bt = make_backtest(
            ["BUY"], [0.01], transaction_cost_bps=0, slippage_bps=0
        )
        bt.initial_capital = True
        with pytest.raises(ValueError, match="Initial capital"):
            PortfolioEngine().run(bt)

    def test_wrong_input_type_is_rejected(self):
        with pytest.raises(TypeError):
            PortfolioEngine().run({"net_returns": [0.01]})


class TestPortfolioConfig:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"initial_capital": 0},
            {"initial_capital": np.nan},
            {"periods_per_year": 0},
            {"periods_per_year": 2.5},
            {"annual_risk_free_rate": -1.0},
            {"annual_risk_free_rate": np.inf},
        ],
    )
    def test_invalid_configuration_is_rejected(self, kwargs):
        with pytest.raises(ValueError):
            PortfolioConfig(**kwargs)


def test_portfolio_engine_rejects_invalid_config_type():
    with pytest.raises(TypeError, match="PortfolioConfig"):
        PortfolioEngine({})


def test_drawdown_is_independent_of_initial_capital_scale():
    bt = make_backtest(
        ["BUY", "HOLD"], [0.0, -0.20],
        initial_capital=0.5, transaction_cost_bps=0, slippage_bps=0,
    )
    result = PortfolioEngine().run(bt)

    assert result.equity_curve.tolist() == pytest.approx([0.5, 0.5, 0.4])
    assert result.metrics["max_drawdown"] == pytest.approx(-0.20)
    assert result.drawdown_curve.tolist() == pytest.approx([0.0, 0.0, -0.20])
