"""
portfolio.py — Portfolio accounting and strategy-level evaluation
-------------------------------------------------------------------
Compounds the cost-adjusted returns produced by BacktestEngine and
calculates portfolio-level performance and risk metrics.

The execution engine determines positions and period returns. This module
does not alter signals, positions, or execution costs; it translates the
net return stream into portfolio values and summary statistics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .backtesting import BacktestResult


@dataclass(frozen=True)
class PortfolioConfig:
    """Settings for portfolio valuation and annualised performance metrics.

    Parameters
    ----------
    initial_capital:
        Optional override for BacktestResult.initial_capital. If omitted,
        the value recorded by the execution engine is used.
    periods_per_year:
        Annualisation factor (252 for daily, 52 for weekly, 12 for monthly).
    annual_risk_free_rate:
        Effective annual risk-free rate used for the Sharpe ratio.
    """

    initial_capital: Optional[float] = None
    periods_per_year: int = 252
    annual_risk_free_rate: float = 0.0

    def __post_init__(self) -> None:
        if self.initial_capital is not None:
            if (
                isinstance(self.initial_capital, (bool, np.bool_))
                or not np.isscalar(self.initial_capital)
                or not np.isfinite(self.initial_capital)
                or self.initial_capital <= 0
            ):
                raise ValueError("initial_capital must be finite and > 0.")

        if (
            isinstance(self.periods_per_year, (bool, np.bool_))
            or not isinstance(self.periods_per_year, (int, np.integer))
            or self.periods_per_year <= 0
        ):
            raise ValueError("periods_per_year must be a positive integer.")

        if (
            isinstance(self.annual_risk_free_rate, (bool, np.bool_))
            or not np.isscalar(self.annual_risk_free_rate)
            or not np.isfinite(self.annual_risk_free_rate)
            or self.annual_risk_free_rate <= -1.0
        ):
            raise ValueError(
                "annual_risk_free_rate must be finite and greater than -1."
            )


@dataclass
class PortfolioResult:
    """Portfolio valuation and performance output.

    ``equity_curve`` contains the initial capital followed by one end-of-period
    value for every backtest observation, so its length is n_periods + 1.
    Period return arrays retain every observation, including HOLD periods.
    """

    initial_capital: float
    final_equity: float
    equity_curve: np.ndarray
    period_returns: np.ndarray
    drawdown_curve: np.ndarray
    transaction_cost_amounts: np.ndarray
    timestamps: Optional[np.ndarray]
    metrics: dict

    @property
    def total_return(self) -> float:
        return float(self.metrics["total_return"])

    @property
    def total_transaction_costs(self) -> float:
        return float(np.sum(self.transaction_cost_amounts))


class PortfolioEngine:
    """Compound a BacktestResult into a portfolio equity curve."""

    def __init__(self, config: Optional[PortfolioConfig] = None) -> None:
        if config is None:
            config = PortfolioConfig()
        if not isinstance(config, PortfolioConfig):
            raise TypeError("config must be a PortfolioConfig instance.")
        self.config = config

    def run(self, backtest_result: BacktestResult) -> PortfolioResult:
        """Value the portfolio and calculate standard performance metrics.

        Net returns are compounded sequentially:
            equity[t] = equity[t-1] * (1 + net_return[t])

        Transaction costs in BacktestResult are expressed as a fraction of
        beginning-of-period equity. Their monetary amount is therefore
        beginning_equity[t] * transaction_costs[t].
        """
        if not isinstance(backtest_result, BacktestResult):
            raise TypeError("backtest_result must be a BacktestResult.")

        net_returns = np.asarray(backtest_result.net_returns, dtype=float)
        costs = np.asarray(backtest_result.transaction_costs, dtype=float)

        if net_returns.ndim != 1 or costs.ndim != 1:
            raise ValueError("Backtest return and cost arrays must be 1D.")
        if len(net_returns) != len(costs):
            raise ValueError("net_returns and transaction_costs must match.")
        if not np.all(np.isfinite(net_returns)):
            raise ValueError("net_returns must contain only finite values.")
        if not np.all(np.isfinite(costs)) or np.any(costs < 0.0):
            raise ValueError("transaction_costs must be finite and non-negative.")
        if np.any(net_returns <= -1.0):
            raise ValueError(
                "net_returns must be greater than -1.0 to keep equity positive."
            )

        raw_initial_capital = (
            self.config.initial_capital
            if self.config.initial_capital is not None
            else backtest_result.initial_capital
        )
        if (
            isinstance(raw_initial_capital, (bool, np.bool_))
            or not np.isscalar(raw_initial_capital)
        ):
            raise ValueError("Initial capital must be a finite number > 0.")
        try:
            initial_capital = float(raw_initial_capital)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "Initial capital must be a finite number > 0."
            ) from exc
        if not np.isfinite(initial_capital) or initial_capital <= 0.0:
            raise ValueError("Initial capital must be a finite number > 0.")

        n_periods = len(net_returns)
        equity_curve = np.empty(n_periods + 1, dtype=float)
        equity_curve[0] = initial_capital

        # Costs are measured against beginning-of-period equity.
        transaction_cost_amounts = np.empty(n_periods, dtype=float)
        for i, period_return in enumerate(net_returns):
            beginning_equity = equity_curve[i]
            transaction_cost_amounts[i] = beginning_equity * costs[i]
            equity_curve[i + 1] = beginning_equity * (1.0 + period_return)

        drawdown_curve = (
            equity_curve / np.maximum.accumulate(equity_curve)
        ) - 1.0

        final_equity = float(equity_curve[-1])
        total_return = final_equity / initial_capital - 1.0

        ppy = int(self.config.periods_per_year)
        annual_rf = float(self.config.annual_risk_free_rate)
        periodic_rf = (1.0 + annual_rf) ** (1.0 / ppy) - 1.0

        if n_periods:
            cagr = (
                (final_equity / initial_capital) ** (ppy / n_periods) - 1.0
            )
        else:
            cagr = float("nan")

        if n_periods >= 2:
            annualised_volatility = float(
                np.std(net_returns, ddof=1) * np.sqrt(ppy)
            )
            excess_returns = net_returns - periodic_rf
            excess_volatility = float(np.std(excess_returns, ddof=1))
            sharpe = (
                float(np.mean(excess_returns) / excess_volatility * np.sqrt(ppy))
                if excess_volatility > 0.0
                else float("nan")
            )
        else:
            annualised_volatility = float("nan")
            sharpe = float("nan")

        # drawdown_curve already includes the initial-capital observation and
        # is normalised by the running equity peak. Taking its minimum avoids
        # passing absolute currency values to utils.max_drawdown(), whose
        # contract expects a cumulative curve normalised to 1.0.
        mdd = float(np.min(drawdown_curve)) if len(drawdown_curve) else 0.0
        calmar = (
            float(cagr / abs(mdd))
            if np.isfinite(cagr) and mdd < 0.0
            else float("nan")
        )

        metrics = {
            "n_periods": int(n_periods),
            "total_return": float(total_return),
            "cagr": float(cagr),
            "annualised_volatility": annualised_volatility,
            "sharpe_ratio": sharpe,
            "max_drawdown": float(mdd),
            "calmar_ratio": calmar,
            "total_transaction_costs": float(np.sum(transaction_cost_amounts)),
            "final_equity": final_equity,
        }

        timestamps = backtest_result.timestamps
        if timestamps is not None:
            timestamps = np.asarray(timestamps)
            if timestamps.ndim != 1 or len(timestamps) != n_periods:
                raise ValueError(
                    "timestamps must be one-dimensional and match net_returns."
                )
            timestamps = timestamps.copy()

        return PortfolioResult(
            initial_capital=initial_capital,
            final_equity=final_equity,
            equity_curve=equity_curve,
            period_returns=net_returns.copy(),
            drawdown_curve=drawdown_curve,
            transaction_cost_amounts=transaction_cost_amounts,
            timestamps=timestamps,
            metrics=metrics,
        )
