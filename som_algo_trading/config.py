"""
config.py
---------
Central hyperparameter configuration for the SOM trading pipeline.
All tunable knobs live here — change them to backtest or optimize.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import math


@dataclass
class TradingConfig:
    """Hyperparameter container for the SOM-based trading pipeline.

    All four phases read from this single object, making it the sole
    source of truth for every experiment.
    """

    # --- Feature engineering ---
    window_size: int = 30

    # --- SOM architecture ---
    grid_rows: int = 10
    grid_cols: int = 10
    sigma: float = 3.0
    learning_rate: float = 0.5
    num_iterations: int = 10_000

    # --- Risk management ---
    anomaly_threshold: Optional[float] = None
    anomaly_percentile: float = 95.0

    # --- Signal generation ---
    min_cluster_samples: int = 30
    win_rate_threshold: float = 0.60
    expected_return_threshold: float = 0.001

    # --- Pipeline behaviour ---
    train_ratio: float = 0.80
    random_state: Optional[int] = 42

    @property
    def total_nodes(self) -> int:
        """Total number of SOM neurons."""
        return self.grid_rows * self.grid_cols

    @staticmethod
    def recommend_grid(n_windows: int) -> Tuple[int, int]:
        """Recommend a square SOM grid using approximately 5 * sqrt(N) nodes."""
        if (
            not isinstance(n_windows, int)
            or isinstance(n_windows, bool)
            or n_windows < 1
        ):
            raise ValueError("n_windows must be a positive integer.")

        target = max(4, int(5 * math.sqrt(n_windows)))
        side = max(2, round(math.sqrt(target)))
        return side, side

    def validate(self) -> None:
        """Raise ValueError when a configuration value is invalid.

        This validation is intentionally consistent with the requirements of
        ForecastingEngine and LiveInference, so invalid configurations fail
        early rather than part-way through pipeline fitting.
        """
        integer_fields = {
            "window_size": self.window_size,
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
            "num_iterations": self.num_iterations,
            "min_cluster_samples": self.min_cluster_samples,
        }
        for name, value in integer_fields.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{name} must be an integer.")

        if self.window_size < 2:
            raise ValueError("window_size must be >= 2.")
        if self.grid_rows < 2 or self.grid_cols < 2:
            raise ValueError("Grid dimensions must be >= 2.")
        if self.num_iterations < 1:
            raise ValueError("num_iterations must be >= 1.")
        if self.min_cluster_samples < 1:
            raise ValueError("min_cluster_samples must be >= 1.")

        float_fields = {
            "sigma": self.sigma,
            "learning_rate": self.learning_rate,
            "anomaly_percentile": self.anomaly_percentile,
            "win_rate_threshold": self.win_rate_threshold,
            "expected_return_threshold": self.expected_return_threshold,
            "train_ratio": self.train_ratio,
        }
        for name, value in float_fields.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite number.")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")

        if self.sigma <= 0:
            raise ValueError("sigma must be > 0.")
        if not (0 < self.learning_rate <= 1):
            raise ValueError("learning_rate must be in (0, 1].")
        if not (0 < self.anomaly_percentile < 100):
            raise ValueError("anomaly_percentile must be between 0 and 100.")
        # ForecastingEngine uses the threshold for both tails. Requiring > 0.5
        # ensures the BUY and SELL criteria are symmetric and non-overlapping.
        if not (0.5 < self.win_rate_threshold <= 1.0):
            raise ValueError(
                "win_rate_threshold must be greater than 0.5 and at most 1.0."
            )
        if self.expected_return_threshold < 0:
            raise ValueError("expected_return_threshold must be >= 0.")
        if not (0 < self.train_ratio < 1):
            raise ValueError("train_ratio must be in (0, 1).")

        if self.anomaly_threshold is not None:
            if (
                isinstance(self.anomaly_threshold, bool)
                or not isinstance(self.anomaly_threshold, (int, float))
                or not math.isfinite(self.anomaly_threshold)
                or self.anomaly_threshold < 0
            ):
                raise ValueError(
                    "anomaly_threshold must be None or a finite non-negative number."
                )

        if self.random_state is not None:
            if (
                not isinstance(self.random_state, int)
                or isinstance(self.random_state, bool)
                or self.random_state < 0
            ):
                raise ValueError("random_state must be None or a non-negative integer.")

    def __repr__(self) -> str:
        lines = [
            "TradingConfig(",
            f"  window_size            = {self.window_size}",
            f"  grid                   = {self.grid_rows}x{self.grid_cols} "
            f"({self.total_nodes} nodes)",
            f"  sigma                  = {self.sigma}",
            f"  learning_rate          = {self.learning_rate}",
            f"  num_iterations         = {self.num_iterations:,}",
            f"  anomaly_threshold      = {self.anomaly_threshold}",
            f"  anomaly_percentile     = {self.anomaly_percentile}",
            f"  min_cluster_samples    = {self.min_cluster_samples}",
            f"  win_rate_threshold     = {self.win_rate_threshold}",
            f"  expected_return_thresh = {self.expected_return_threshold}",
            f"  train_ratio            = {self.train_ratio}",
            f"  random_state           = {self.random_state}",
            ")",
        ]
        return "\n".join(lines)
