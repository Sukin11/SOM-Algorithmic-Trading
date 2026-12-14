"""
evaluation.py — Strategy diagnostics and benchmark comparison
-------------------------------------------------------------
Evaluates a completed BacktestResult. This module is deliberately separate
from execution and portfolio accounting: it does not generate signals,
change positions, or rerun the strategy.

Trade definition
----------------
A trade is one continuous non-zero position episode. A transition from long
to short (or short to long) closes the previous episode and opens a new one.
An episode still open at the end of the sample is marked to market and counted
as an open trade.

Trade-level returns compound episode-specific portfolio contributions
(not returns on separately allocated trade capital). They are therefore
useful as portfolio-contribution diagnostics, not standalone position
ROI measures. Market P&L during a reversal period belongs to the newly
applied position;
execution costs are split between closing and opening legs in proportion to
their turnover. Costs on a flat exit belong to the closing episode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .backtesting import BacktestResult
from .utils import max_drawdown


@dataclass(frozen=True)
class EvaluationConfig:
    """Annualisation and risk-free-rate settings for evaluation."""

    periods_per_year: int = 252
    annual_risk_free_rate: float = 0.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.periods_per_year, (bool, np.bool_))
            or not isinstance(self.periods_per_year, (int, np.integer))
            or self.periods_per_year <= 0
        ):
            raise ValueError("periods_per_year must be a positive integer.")
        if (
            isinstance(self.annual_risk_free_rate, (bool, np.bool_))
            or not isinstance(
                self.annual_risk_free_rate,
                (int, float, np.integer, np.floating),
            )
            or not np.isfinite(self.annual_risk_free_rate)
            or self.annual_risk_free_rate <= -1.0
        ):
            raise ValueError(
                "annual_risk_free_rate must be finite and greater than -1."
            )


@dataclass
class EvaluationResult:
    """Structured strategy diagnostics and benchmark comparison."""

    strategy_metrics: dict
    trading_metrics: dict
    benchmarks: dict
    trade_returns: np.ndarray
    trade_directions: np.ndarray
    trade_status: np.ndarray
    benchmark_equity_curves: dict


class StrategyEvaluator:
    """Evaluate strategy performance, trading behaviour and benchmarks."""

    def __init__(self, config: Optional[EvaluationConfig] = None) -> None:
        if config is None:
            config = EvaluationConfig()
        self.config = config
        if not isinstance(self.config, EvaluationConfig):
            raise TypeError("config must be an EvaluationConfig instance.")

    def run(self, backtest_result: BacktestResult) -> EvaluationResult:
        """Evaluate a BacktestResult and compare it with simple benchmarks.

        Benchmarks:
        - buy_and_hold: remain 100% long in the underlying asset;
        - cash: remain uninvested with a zero return each period.

        Benchmark returns are gross asset returns and do not include the
        strategy's transaction costs. They are reference portfolios, not
        executable strategies with matched turnover or financing assumptions.
        """
        if not isinstance(backtest_result, BacktestResult):
            raise TypeError("backtest_result must be a BacktestResult.")

        positions = np.asarray(backtest_result.positions, dtype=float)
        asset_returns = np.asarray(backtest_result.asset_returns, dtype=float)
        net_returns = np.asarray(backtest_result.net_returns, dtype=float)
        gross_returns = np.asarray(backtest_result.gross_returns, dtype=float)
        turnover = np.asarray(backtest_result.turnover, dtype=float)
        costs = np.asarray(backtest_result.transaction_costs, dtype=float)

        arrays = {
            "positions": positions,
            "asset_returns": asset_returns,
            "net_returns": net_returns,
            "gross_returns": gross_returns,
            "turnover": turnover,
            "transaction_costs": costs,
        }
        for name, values in arrays.items():
            if values.ndim != 1:
                raise ValueError(f"{name} must be one-dimensional.")
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must contain only finite values.")

        lengths = {len(values) for values in arrays.values()}
        if len(lengths) != 1:
            raise ValueError("All BacktestResult arrays must have equal lengths.")
        if np.any(net_returns <= -1.0):
            raise ValueError("net_returns must be greater than -1.0.")
        if np.any(asset_returns < -1.0):
            raise ValueError("asset_returns cannot be below -1.0.")
        if np.any(turnover < 0.0) or np.any(costs < 0.0):
            raise ValueError("turnover and transaction costs cannot be negative.")

        try:
            final_position = float(backtest_result.final_position)
        except (TypeError, ValueError) as exc:
            raise ValueError("final_position must be a finite number.") from exc
        if not np.isfinite(final_position):
            raise ValueError("final_position must be a finite number.")

        strategy_metrics = self._performance_metrics(net_returns)
        trading_metrics, trade_returns, trade_directions, trade_status = (
            self._trading_diagnostics(
                positions=positions,
                gross_returns=gross_returns,
                net_returns=net_returns,
                turnover=turnover,
                costs=costs,
                final_position=final_position,
            )
        )

        benchmark_returns = {
            "buy_and_hold": asset_returns,
            "cash": np.zeros(len(asset_returns), dtype=float),
        }
        benchmarks = {}
        benchmark_equity_curves = {}
        for name, returns in benchmark_returns.items():
            metrics, equity = self._metrics_and_equity(returns)
            benchmarks[name] = metrics
            benchmark_equity_curves[name] = equity

        return EvaluationResult(
            strategy_metrics=strategy_metrics,
            trading_metrics=trading_metrics,
            benchmarks=benchmarks,
            trade_returns=trade_returns,
            trade_directions=trade_directions,
            trade_status=trade_status,
            benchmark_equity_curves=benchmark_equity_curves,
        )

    def _performance_metrics(self, returns: np.ndarray) -> dict:
        metrics, _ = self._metrics_and_equity(returns)
        return metrics

    def _metrics_and_equity(self, returns: np.ndarray) -> tuple[dict, np.ndarray]:
        returns = np.asarray(returns, dtype=float)
        if returns.ndim != 1 or not np.all(np.isfinite(returns)):
            raise ValueError("returns must be a finite one-dimensional array.")
        if np.any(returns <= -1.0):
            raise ValueError("returns must be greater than -1.0.")

        ppy = int(self.config.periods_per_year)
        annual_rf = float(self.config.annual_risk_free_rate)
        periodic_rf = (1.0 + annual_rf) ** (1.0 / ppy) - 1.0

        equity = np.concatenate(([1.0], np.cumprod(1.0 + returns)))
        n_periods = len(returns)
        total_return = float(equity[-1] - 1.0)

        if n_periods:
            cagr = float(equity[-1] ** (ppy / n_periods) - 1.0)
        else:
            cagr = float("nan")

        if n_periods >= 2:
            volatility = float(np.std(returns, ddof=1) * np.sqrt(ppy))
            excess = returns - periodic_rf
            downside = np.minimum(excess, 0.0)
            downside_deviation = float(
                np.sqrt(np.mean(np.square(downside))) * np.sqrt(ppy)
            )
            excess_std = float(np.std(excess, ddof=1))
            sharpe = (
                float(np.mean(excess) / excess_std * np.sqrt(ppy))
                if excess_std > 0.0 else float("nan")
            )
            sortino = (
                float(np.mean(excess) * ppy / downside_deviation)
                if downside_deviation > 0.0 else float("nan")
            )
        else:
            volatility = float("nan")
            downside_deviation = float("nan")
            sharpe = float("nan")
            sortino = float("nan")

        mdd = max_drawdown(equity)
        calmar = (
            float(cagr / abs(mdd))
            if np.isfinite(cagr) and mdd < 0.0 else float("nan")
        )
        drawdown = equity / np.maximum.accumulate(equity) - 1.0
        max_dd_duration, recovery_periods = self._drawdown_durations(drawdown)

        return (
            {
                "n_periods": int(n_periods),
                "total_return": total_return,
                "cagr": cagr,
                "annualised_volatility": volatility,
                "annualised_downside_deviation": downside_deviation,
                "sharpe_ratio": sharpe,
                "sortino_ratio": sortino,
                "max_drawdown": float(mdd),
                "calmar_ratio": calmar,
                "max_drawdown_duration": int(max_dd_duration),
                "longest_recovery_periods": int(recovery_periods),
            },
            equity,
        )

    @staticmethod
    def _drawdown_durations(drawdown: np.ndarray) -> tuple[int, int]:
        """Return longest underwater duration and longest completed recovery.

        ``drawdown`` is indexed over equity observations, including initial
        equity at index zero. Underwater duration counts observations below
        the previous peak. Recovery duration counts return periods from the
        last peak observation through the observation that restores the peak.
        An unfinished drawdown contributes to underwater duration but not to
        completed recovery duration.
        """
        underwater_run = 0
        max_underwater = 0
        longest_recovery = 0
        peak_index = 0
        in_drawdown = False

        for index, value in enumerate(drawdown):
            if value < 0.0:
                underwater_run += 1
                max_underwater = max(max_underwater, underwater_run)
                in_drawdown = True
            else:
                if in_drawdown:
                    longest_recovery = max(longest_recovery, index - peak_index)
                underwater_run = 0
                peak_index = index
                in_drawdown = False

        return max_underwater, longest_recovery

    @staticmethod
    def _trading_diagnostics(
        positions: np.ndarray,
        gross_returns: np.ndarray,
        net_returns: np.ndarray,
        turnover: np.ndarray,
        costs: np.ndarray,
        final_position: float = 0.0,
    ) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
        """Summarise position episodes and attribute execution costs by trade.

        Gross P&L belongs to the position applied during that period. On a
        flat exit, the exit cost is assigned to the closing trade. On a
        reversal, the period cost is split between the closing and opening
        legs in proportion to their turnover. Any additional final-liquidation
        turnover is therefore assigned to the newly opened/current trade.
        """
        trade_returns = []
        trade_directions = []
        trade_status = []
        current_direction = 0
        current_period_returns = []
        previous_end_weight = 0.0

        def close_trade(status: str) -> None:
            nonlocal current_direction, current_period_returns
            if current_direction != 0:
                compounded = np.prod(1.0 + np.asarray(current_period_returns))
                trade_returns.append(float(compounded - 1.0))
                trade_directions.append(
                    "LONG" if current_direction > 0 else "SHORT"
                )
                trade_status.append(status)
            current_direction = 0
            current_period_returns = []

        for position, gross_return, net_return, period_turnover, period_cost in zip(
            positions, gross_returns, net_returns, turnover, costs
        ):
            direction = int(np.sign(position))

            if direction == 0:
                if current_direction != 0:
                    # This period is the exit execution; its gross P&L is zero.
                    current_period_returns.append(float(gross_return - period_cost))
                    close_trade("CLOSED")
                previous_end_weight = 0.0
                continue

            if current_direction == 0:
                # Opening from flat: entry (and possible final exit) costs
                # belong to the newly opened episode.
                current_direction = direction
                current_period_returns = [float(gross_return - period_cost)]

            elif direction != current_direction:
                # A reversal has two execution legs. BacktestEngine's turnover
                # also includes final liquidation, if enabled on this period.
                closing_turnover = abs(previous_end_weight)
                closing_cost = (
                    period_cost * closing_turnover / period_turnover
                    if period_turnover > 0.0 else 0.0
                )
                opening_and_exit_cost = period_cost - closing_cost

                # The old trade earns no reversal-period market P&L: the new
                # position is the one exposed to this period's asset return.
                current_period_returns.append(float(-closing_cost))
                close_trade("REVERSED")

                current_direction = direction
                current_period_returns = [
                    float(gross_return - opening_and_exit_cost)
                ]

            else:
                # Rebalances that preserve direction are charged to this trade.
                current_period_returns.append(float(gross_return - period_cost))

            # Carry the actual post-return weight into the next period.
            # gross_return / position recovers the underlying asset return.
            asset_return = gross_return / position
            end_equity_factor = 1.0 + net_return
            previous_end_weight = (
                position * (1.0 + asset_return) / end_equity_factor
            )

        if current_direction != 0:
            if final_position == 0.0:
                close_trade("LIQUIDATED")
            else:
                close_trade("OPEN_AT_END")

        trade_returns_array = np.asarray(trade_returns, dtype=float)
        directions_array = np.asarray(trade_directions, dtype=object)
        status_array = np.asarray(trade_status, dtype=object)

        n_trades = len(trade_returns_array)
        winning = trade_returns_array > 0.0
        losing = trade_returns_array < 0.0
        wins = trade_returns_array[winning]
        losses = trade_returns_array[losing]

        gross_profit = float(np.sum(wins)) if len(wins) else 0.0
        gross_loss = float(abs(np.sum(losses))) if len(losses) else 0.0
        profit_factor = (
            float(gross_profit / gross_loss)
            if gross_loss > 0.0
            else (float("inf") if gross_profit > 0.0 else float("nan"))
        )

        n_long = int(np.sum(directions_array == "LONG"))
        n_short = int(np.sum(directions_array == "SHORT"))
        n_closed = int(np.sum(status_array != "OPEN_AT_END"))
        n_open = int(np.sum(status_array == "OPEN_AT_END"))

        n_periods = len(positions)
        active = np.abs(positions) > 0.0
        long_periods = positions > 0.0
        short_periods = positions < 0.0

        trading_metrics = {
            "n_trades": int(n_trades),
            "n_closed_trades": n_closed,
            "n_open_trades": n_open,
            "n_long_trades": n_long,
            "n_short_trades": n_short,
            "win_rate": float(np.mean(winning)) if n_trades else float("nan"),
            "average_trade_return": (
                float(np.mean(trade_returns_array)) if n_trades else float("nan")
            ),
            "average_winning_trade": (
                float(np.mean(wins)) if len(wins) else float("nan")
            ),
            "average_losing_trade": (
                float(np.mean(losses)) if len(losses) else float("nan")
            ),
            "profit_factor": profit_factor,
            "exposure": float(np.mean(active)) if n_periods else 0.0,
            "long_exposure": float(np.mean(long_periods)) if n_periods else 0.0,
            "short_exposure": float(np.mean(short_periods)) if n_periods else 0.0,
            "average_absolute_position": (
                float(np.mean(np.abs(positions))) if n_periods else 0.0
            ),
            "total_turnover": float(np.sum(turnover)),
            "total_transaction_costs_return": float(np.sum(costs)),
            "n_periods": int(n_periods),
        }
        return (
            trading_metrics,
            trade_returns_array,
            directions_array,
            status_array,
        )
