"""
backtesting.py — Target-weight execution engine for the SOM trading pipeline
----------------------------------------------------------------------------
Converts BUY / SELL / HOLD forecasts into target portfolio weights and
calculates gross returns, turnover, execution costs, and net returns.

Timing convention
-----------------
DataEngineer already aligns each feature window with its next-period return.
The signal at index i is therefore applied directly to forward_returns[i].
No additional signal shift is performed.

Target-weight convention
------------------------
BUY  -> rebalance to +position_size.
SELL -> rebalance to -position_size (or zero when shorting is disabled).
HOLD -> do not rebalance; carry the previous end-of-period weight forward.

After each return, the position weight drifts with the asset return and the
portfolio's net return. The next rebalance's turnover is measured from this
drifted weight, not from the previous target weight.

Transaction costs and slippage are charged as a fraction of beginning-of-
period equity. If final liquidation is enabled, the final exit notional is
marked to market at the end of the final return period and its cost is
included in the final observation.

This is a target-weight return model. It does not model individual shares,
cash interest, financing, borrow fees, margin calls, order-book fills, or
market impact beyond the configurable basis-point slippage assumption.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from .forecaster import Signal


@dataclass(frozen=True)
class ExecutionConfig:
    """Configuration for target-weight execution.

    Parameters
    ----------
    initial_capital:
        Starting portfolio value. Equity accounting is performed by
        portfolio.py.
    position_size:
        Absolute target portfolio weight for BUY and SELL, between 0 and 1.
        Actual weights may drift outside this range between rebalances.
    transaction_cost_bps:
        Commission/fees per unit of traded notional, in basis points.
    slippage_bps:
        Slippage per unit of traded notional, in basis points.
    allow_short:
        If False, SELL targets zero exposure.
    liquidate_at_end:
        If True, close the final marked-to-market position after the last
        return. The exit turnover and cost are included in the final period.
    """

    initial_capital: float = 100_000.0
    position_size: float = 1.0
    transaction_cost_bps: float = 5.0
    slippage_bps: float = 5.0
    allow_short: bool = True
    liquidate_at_end: bool = False

    def __post_init__(self) -> None:
        numeric_fields = {
            "initial_capital": self.initial_capital,
            "position_size": self.position_size,
            "transaction_cost_bps": self.transaction_cost_bps,
            "slippage_bps": self.slippage_bps,
        }
        for name, value in numeric_fields.items():
            if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
                raise ValueError(f"{name} must be a finite number.")
            try:
                finite = np.isfinite(value)
            except TypeError as exc:
                raise ValueError(f"{name} must be a finite number.") from exc
            if not finite:
                raise ValueError(f"{name} must be finite.")

        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be > 0.")
        if not 0.0 < self.position_size <= 1.0:
            raise ValueError("position_size must be in (0, 1].")
        if self.transaction_cost_bps < 0:
            raise ValueError("transaction_cost_bps must be >= 0.")
        if self.slippage_bps < 0:
            raise ValueError("slippage_bps must be >= 0.")
        if not isinstance(self.allow_short, (bool, np.bool_)):
            raise ValueError("allow_short must be a boolean.")
        if not isinstance(self.liquidate_at_end, (bool, np.bool_)):
            raise ValueError("liquidate_at_end must be a boolean.")


@dataclass
class BacktestResult:
    """Period-by-period output produced by :class:`BacktestEngine`.

    Arrays have one element per supplied signal/forward-return pair.
    ``positions`` are the actual target weights held during each return
    period, after any rebalance at that period's start. ``turnover`` includes
    start-of-period rebalances and, when enabled, final liquidation.
    ``final_position`` is the marked-to-market weight after the final period,
    or zero when final liquidation is enabled.
    """

    signals: np.ndarray
    positions: np.ndarray
    asset_returns: np.ndarray
    gross_returns: np.ndarray
    transaction_costs: np.ndarray
    net_returns: np.ndarray
    turnover: np.ndarray
    timestamps: Optional[np.ndarray] = None
    anomaly_flags: Optional[np.ndarray] = None
    initial_capital: float = 100_000.0
    final_position: float = 0.0

    @property
    def total_transaction_costs(self) -> float:
        """Sum of transaction-cost and slippage deductions, in return units."""
        return float(np.sum(self.transaction_costs))

    @property
    def total_turnover(self) -> float:
        """Sum of traded notional, measured relative to each period's start equity."""
        return float(np.sum(self.turnover))


class BacktestEngine:
    """Convert aligned SOM forecasts into target-weight net returns."""

    def __init__(self, config: Optional[ExecutionConfig] = None) -> None:
        if config is None:
            config = ExecutionConfig()
        if not isinstance(config, ExecutionConfig):
            raise TypeError("config must be an ExecutionConfig instance.")
        self.config = config

    @staticmethod
    def _extract_signal(value: Any) -> str:
        """Accept a Signal string or an object (e.g. ForecastResult)."""
        signal = getattr(value, "signal", value)
        if not isinstance(signal, str):
            raise ValueError("Each signal must be BUY, SELL, or HOLD.")
        signal = signal.upper()
        if signal not in (Signal.BUY, Signal.SELL, Signal.HOLD):
            raise ValueError(
                f"Unknown signal {signal!r}; expected BUY, SELL, or HOLD."
            )
        return signal

    def _target_position(self, signal: str, previous_position: float) -> float:
        size = float(self.config.position_size)
        if signal == Signal.BUY:
            return size
        if signal == Signal.SELL:
            return -size if self.config.allow_short else 0.0
        # HOLD does not rebalance: preserve the actual drifted weight.
        return previous_position

    def run(
        self,
        signals: Sequence[Any],
        forward_returns: Sequence[float],
        timestamps: Optional[Sequence[Any]] = None,
        anomaly_flags: Optional[Sequence[bool]] = None,
    ) -> BacktestResult:
        """Run execution simulation on aligned signal/return observations.

        ``positions[i]`` is the portfolio weight applied to
        ``forward_returns[i]``. ``turnover[i]`` includes the rebalance at the
        start of the period and, for the final observation, any liquidation
        trade at the end of that period.
        """
        raw_signals = list(signals)
        returns = np.asarray(forward_returns, dtype=float)

        if returns.ndim != 1:
            raise ValueError("forward_returns must be one-dimensional.")
        if len(raw_signals) != len(returns):
            raise ValueError(
                "signals and forward_returns must have identical lengths."
            )
        if not np.all(np.isfinite(returns)):
            raise ValueError("forward_returns must contain only finite values.")
        if np.any(returns < -1.0):
            raise ValueError("Simple forward returns cannot be below -1.0.")

        normalized_signals = np.asarray(
            [self._extract_signal(item) for item in raw_signals], dtype=object
        )
        n_obs = len(returns)

        timestamp_array = None
        if timestamps is not None:
            timestamp_array = np.asarray(list(timestamps))
            if timestamp_array.ndim != 1 or len(timestamp_array) != n_obs:
                raise ValueError(
                    "timestamps must be one-dimensional and match signals."
                )

        anomaly_array = None
        if anomaly_flags is not None:
            anomaly_array = np.asarray(list(anomaly_flags))
            if anomaly_array.ndim != 1 or len(anomaly_array) != n_obs:
                raise ValueError(
                    "anomaly_flags must be one-dimensional and match signals."
                )
            if anomaly_array.dtype.kind != "b":
                raise ValueError("anomaly_flags must contain boolean values.")
            anomaly_array = anomaly_array.astype(bool, copy=True)

        positions = np.zeros(n_obs, dtype=float)
        turnover = np.zeros(n_obs, dtype=float)
        transaction_costs = np.zeros(n_obs, dtype=float)
        gross_returns = np.zeros(n_obs, dtype=float)
        net_returns = np.zeros(n_obs, dtype=float)

        previous_end_weight = 0.0
        cost_rate = (
            float(self.config.transaction_cost_bps)
            + float(self.config.slippage_bps)
        ) / 10_000.0

        for i, signal in enumerate(normalized_signals):
            # Rebalance from the actual drifted weight to the new target.
            target_weight = self._target_position(
                str(signal), previous_end_weight
            )
            positions[i] = target_weight
            entry_turnover = abs(target_weight - previous_end_weight)

            gross_return = target_weight * returns[i]
            period_turnover = entry_turnover

            # Liquidation occurs after the final asset return. Its notional
            # is the marked-to-market position value relative to beginning
            # equity, namely |weight * (1 + asset return)|.
            if self.config.liquidate_at_end and i == n_obs - 1:
                exit_turnover = abs(target_weight * (1.0 + returns[i]))
                period_turnover += exit_turnover

            period_cost = period_turnover * cost_rate
            net_return = gross_return - period_cost

            # A non-positive NAV cannot support subsequent target weights.
            if net_return <= -1.0:
                raise ValueError(
                    "The portfolio would be insolvent (net return <= -100%) "
                    f"at observation {i}."
                )

            turnover[i] = period_turnover
            gross_returns[i] = gross_return
            transaction_costs[i] = period_cost
            net_returns[i] = net_return

            if self.config.liquidate_at_end and i == n_obs - 1:
                previous_end_weight = 0.0
            else:
                # Mark the position to market and express it as a fraction
                # of end-of-period net equity. Costs reduce the denominator.
                end_equity_factor = 1.0 + net_return
                previous_end_weight = (
                    target_weight * (1.0 + returns[i]) / end_equity_factor
                )

        final_position = float(previous_end_weight)

        return BacktestResult(
            signals=normalized_signals,
            positions=positions,
            asset_returns=returns.copy(),
            gross_returns=gross_returns,
            transaction_costs=transaction_costs,
            net_returns=net_returns,
            turnover=turnover,
            timestamps=timestamp_array,
            anomaly_flags=anomaly_array,
            initial_capital=float(self.config.initial_capital),
            final_position=final_position,
        )
