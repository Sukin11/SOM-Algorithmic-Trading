"""
forecaster.py — Phase 4: Statistical Forecasting Engine
-------------------------------------------------------
Uses historical T+1 returns associated with a SOM neuron to calculate
conditional return statistics and generate BUY / SELL / HOLD signals.

The signal rule remains unchanged:
    BUY  if win_rate >= win_rate_threshold AND mean_return >= threshold
    SELL if win_rate <= (1 - win_rate_threshold) AND mean_return <= -threshold
    HOLD otherwise, or when the cluster has too few observations.

Additional diagnostics include median return, sample standard deviation,
standard error, an approximate 95% normal confidence interval for the mean,
and a 95% Wilson interval for the win rate.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class Signal:
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass
class ForecastResult:
    """Result returned by :meth:`ForecastingEngine.predict`."""

    signal: str
    bmu: Tuple[int, int]
    n_matches: int
    expected_return: Optional[float]
    win_rate: Optional[float]
    reason: str
    matched_returns: Optional[np.ndarray] = field(default=None, repr=False)

    # Added diagnostic fields. Defaults preserve existing construction sites
    # in pipeline.py and elsewhere.
    median_return: Optional[float] = None
    std_return: Optional[float] = None
    standard_error: Optional[float] = None
    mean_ci_lower: Optional[float] = None
    mean_ci_upper: Optional[float] = None
    win_rate_ci_lower: Optional[float] = None
    win_rate_ci_upper: Optional[float] = None

    def summary(self) -> str:
        lines = [
            f"Signal          : {self.signal}",
            f"BMU             : {self.bmu}",
            f"Cluster matches : {self.n_matches}",
        ]
        if self.expected_return is not None:
            lines.append(f"Mean return     : {self.expected_return:+.4%}")
        if self.median_return is not None:
            lines.append(f"Median return   : {self.median_return:+.4%}")
        if self.win_rate is not None:
            lines.append(f"Win rate        : {self.win_rate:.2%}")
        if self.std_return is not None:
            lines.append(f"Return std. dev.: {self.std_return:.4%}")
        if self.mean_ci_lower is not None and self.mean_ci_upper is not None:
            lines.append(
                "Mean 95% approx.: "
                f"[{self.mean_ci_lower:+.4%}, {self.mean_ci_upper:+.4%}]"
            )
        if (
            self.win_rate_ci_lower is not None
            and self.win_rate_ci_upper is not None
        ):
            lines.append(
                "Win-rate 95% CI : "
                f"[{self.win_rate_ci_lower:.2%}, "
                f"{self.win_rate_ci_upper:.2%}]"
            )
        lines.append(f"Reason          : {self.reason}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"ForecastResult(signal={self.signal!r}, bmu={self.bmu}, "
            f"matches={self.n_matches}, E[r]={self.expected_return}, "
            f"win_rate={self.win_rate})"
        )


class ForecastingEngine:
    """
    Statistical forecasting using historical forward returns by SOM neuron.

    Parameters
    ----------
    cluster_map : dict
        {(row, col): [training_window_index, ...]} from SOMCore.
    forward_returns : array-like, shape (n_train,)
        T+1 returns aligned row-for-row with the training windows.
    min_cluster_samples : int
        Minimum historical matches required before a directional signal
        may be generated.
    win_rate_threshold : float
        Positive-return share required for BUY. Must be in (0.5, 1].
    expected_return_threshold : float
        Minimum absolute conditional mean return required for a signal.
    """

    def __init__(
        self,
        cluster_map: Dict[Tuple[int, int], List[int]],
        forward_returns: np.ndarray,
        min_cluster_samples: int = 30,
        win_rate_threshold: float = 0.60,
        expected_return_threshold: float = 0.001,
    ) -> None:
        if (
            not isinstance(min_cluster_samples, (int, np.integer))
            or isinstance(min_cluster_samples, bool)
            or min_cluster_samples < 1
        ):
            raise ValueError("min_cluster_samples must be a positive integer.")

        if not np.isfinite(win_rate_threshold) or not (
            0.5 < win_rate_threshold <= 1.0
        ):
            raise ValueError(
                "win_rate_threshold must be greater than 0.5 and at most 1.0."
            )

        if (
            not np.isfinite(expected_return_threshold)
            or expected_return_threshold < 0
        ):
            raise ValueError(
                "expected_return_threshold must be finite and non-negative."
            )

        self.forward_returns = np.asarray(forward_returns, dtype=float)
        if self.forward_returns.ndim != 1:
            raise ValueError("forward_returns must be a one-dimensional array.")
        if not np.all(np.isfinite(self.forward_returns)):
            raise ValueError("forward_returns contains NaN or Inf values.")

        self.cluster_map = self._validate_cluster_map(cluster_map)
        self.min_cluster_samples = int(min_cluster_samples)
        self.win_rate_threshold = float(win_rate_threshold)
        self.expected_return_threshold = float(expected_return_threshold)

    def predict(self, bmu: Tuple[int, int]) -> ForecastResult:
        """Generate a BUY, SELL, or HOLD forecast for the requested BMU."""
        bmu = self._validate_bmu(bmu)
        indices = self.cluster_map.get(bmu, [])
        n_matches = len(indices)

        if n_matches < self.min_cluster_samples:
            reason = (
                f"Cluster {bmu} has only {n_matches} historical matches "
                f"(minimum required: {self.min_cluster_samples})."
            )
            logger.info("HOLD — %s", reason)
            return ForecastResult(
                signal=Signal.HOLD,
                bmu=bmu,
                n_matches=n_matches,
                expected_return=None,
                win_rate=None,
                reason=reason,
            )

        matched_returns = self.forward_returns[np.asarray(indices, dtype=int)]
        metrics = self._calculate_metrics(matched_returns)

        signal, reason = self._determine_signal(
            metrics["mean_return"], metrics["win_rate"], bmu, n_matches
        )

        logger.info(
            "%s | BMU=%s | mean=%.5f | win_rate=%.3f | n=%d",
            signal, bmu, metrics["mean_return"], metrics["win_rate"], n_matches,
        )

        return ForecastResult(
            signal=signal,
            bmu=bmu,
            n_matches=n_matches,
            expected_return=metrics["mean_return"],
            win_rate=metrics["win_rate"],
            reason=reason,
            matched_returns=matched_returns.copy(),
            median_return=metrics["median_return"],
            std_return=metrics["std_return"],
            standard_error=metrics["standard_error"],
            mean_ci_lower=metrics["mean_ci_lower"],
            mean_ci_upper=metrics["mean_ci_upper"],
            win_rate_ci_lower=metrics["win_rate_ci_lower"],
            win_rate_ci_upper=metrics["win_rate_ci_upper"],
        )

    def cluster_statistics(self) -> Dict[Tuple[int, int], dict]:
        """
        Return diagnostics for every occupied neuron.

        The minimum sample rule is applied here as well as in predict(),
        so low-count clusters are labelled HOLD consistently.
        """
        stats: Dict[Tuple[int, int], dict] = {}

        for bmu, indices in self.cluster_map.items():
            ret = self.forward_returns[np.asarray(indices, dtype=int)]
            n = len(ret)

            if n < self.min_cluster_samples:
                stats[bmu] = {
                    "n": n,
                    "mean_return": float(np.mean(ret)),
                    "median_return": float(np.median(ret)),
                    "std_return": float(np.std(ret, ddof=1)) if n > 1 else 0.0,
                    "win_rate": float(np.mean(ret > 0)),
                    "standard_error": (
                        float(np.std(ret, ddof=1) / np.sqrt(n)) if n > 1 else None
                    ),
                    "mean_ci_lower": None,
                    "mean_ci_upper": None,
                    "win_rate_ci_lower": None,
                    "win_rate_ci_upper": None,
                    "signal": Signal.HOLD,
                    "reason": (
                        f"Insufficient historical matches: {n}; "
                        f"minimum required: {self.min_cluster_samples}."
                    ),
                }
                continue

            metrics = self._calculate_metrics(ret)
            signal, reason = self._determine_signal(
                metrics["mean_return"], metrics["win_rate"], bmu, n
            )
            stats[bmu] = {
                "n": n,
                **metrics,
                "signal": signal,
                "reason": reason,
            }

        return stats

    # ------------------------------------------------------------------ #
    # Statistical helpers                                                #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _calculate_metrics(returns: np.ndarray) -> dict:
        """Calculate descriptive metrics and approximate confidence intervals."""
        returns = np.asarray(returns, dtype=float)
        n = len(returns)
        if n == 0:
            raise ValueError("Cannot calculate statistics for an empty sample.")

        mean_return = float(np.mean(returns))
        median_return = float(np.median(returns))
        win_rate = float(np.mean(returns > 0))

        # Sample standard deviation (ddof=1), rather than population SD.
        std_return = float(np.std(returns, ddof=1)) if n > 1 else 0.0
        standard_error = std_return / np.sqrt(n) if n > 1 else 0.0

        # Approximate 95% normal interval for the conditional mean.
        mean_margin = 1.96 * standard_error
        mean_ci_lower = mean_return - mean_margin
        mean_ci_upper = mean_return + mean_margin

        # 95% Wilson score interval for a binomial proportion.
        # This behaves better than the simple Wald interval near 0 or 1.
        z = 1.96
        denominator = 1.0 + (z * z / n)
        center = (win_rate + z * z / (2.0 * n)) / denominator
        half_width = (
            z
            * np.sqrt(
                (win_rate * (1.0 - win_rate) / n)
                + (z * z / (4.0 * n * n))
            )
            / denominator
        )

        return {
            "mean_return": mean_return,
            "median_return": median_return,
            "std_return": std_return,
            "win_rate": win_rate,
            "standard_error": float(standard_error),
            "mean_ci_lower": float(mean_ci_lower),
            "mean_ci_upper": float(mean_ci_upper),
            "win_rate_ci_lower": float(max(0.0, center - half_width)),
            "win_rate_ci_upper": float(min(1.0, center + half_width)),
        }

    def _determine_signal(
        self,
        expected_return: float,
        win_rate: float,
        bmu: Tuple[int, int],
        n: int,
    ) -> Tuple[str, str]:
        """Apply the existing two-threshold signal rule."""
        wrt = self.win_rate_threshold
        ert = self.expected_return_threshold

        if win_rate >= wrt and expected_return >= ert:
            signal = Signal.BUY
            reason = (
                f"Cluster {bmu}: WR={win_rate:.2%} >= {wrt:.0%} and "
                f"E[r]={expected_return:+.4%} >= {ert:.3%} ({n} matches)."
            )
        elif win_rate <= (1.0 - wrt) and expected_return <= -ert:
            signal = Signal.SELL
            reason = (
                f"Cluster {bmu}: WR={win_rate:.2%} <= {1.0-wrt:.0%} and "
                f"E[r]={expected_return:+.4%} <= {-ert:.3%} ({n} matches)."
            )
        else:
            signal = Signal.HOLD
            reason = (
                f"Cluster {bmu}: WR={win_rate:.2%}, "
                f"E[r]={expected_return:+.4%} — insufficient directional "
                f"conviction ({n} matches)."
            )
        return signal, reason

    def _validate_cluster_map(
        self, cluster_map: Dict[Tuple[int, int], List[int]]
    ) -> Dict[Tuple[int, int], List[int]]:
        if not isinstance(cluster_map, dict):
            raise TypeError("cluster_map must be a dictionary.")

        validated: Dict[Tuple[int, int], List[int]] = {}
        seen_indices = set()

        for bmu, raw_indices in cluster_map.items():
            bmu = self._validate_bmu(bmu)
            indices = list(raw_indices)

            if not indices:
                continue

            clean_indices = []
            for idx in indices:
                if (
                    not isinstance(idx, (int, np.integer))
                    or isinstance(idx, bool)
                ):
                    raise TypeError("Cluster indices must be integers.")
                idx = int(idx)
                if idx < 0 or idx >= len(self.forward_returns):
                    raise IndexError(
                        f"Cluster index {idx} is outside forward_returns "
                        f"(length {len(self.forward_returns)})."
                    )
                if idx in seen_indices:
                    raise ValueError(
                        f"Training index {idx} appears more than once in "
                        "cluster_map. Each training window must map to one BMU."
                    )
                seen_indices.add(idx)
                clean_indices.append(idx)

            validated[bmu] = clean_indices

        return validated

    @staticmethod
    def _validate_bmu(bmu: Tuple[int, int]) -> Tuple[int, int]:
        if (
            not isinstance(bmu, (tuple, list))
            or len(bmu) != 2
            or any(
                not isinstance(v, (int, np.integer)) or isinstance(v, bool)
                for v in bmu
            )
        ):
            raise TypeError("bmu must be a (row, col) pair of integers.")
        return int(bmu[0]), int(bmu[1])

    def __repr__(self) -> str:
        return (
            f"ForecastingEngine("
            f"clusters={len(self.cluster_map)}, "
            f"win_rate_thresh={self.win_rate_threshold}, "
            f"er_thresh={self.expected_return_threshold}, "
            f"min_samples={self.min_cluster_samples})"
        )
