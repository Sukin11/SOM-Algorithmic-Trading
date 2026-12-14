"""
som.py — Phase 2: SOM Core (Training & Clustering)
---------------------------------------------------
Implements a MiniSom-backed Self-Organizing Map with:
    * PCA-based weight initialisation.
    * Training on standardised sliding-window observations.
    * Historical mapping: every training window -> its BMU.
    * A cluster_map: {(row, col): [training-window indices]}.
    * Per-observation training quantisation errors.

This revision preserves the existing SOM methodology while adding stricter
input/hyperparameter validation and safer model-state handling.
"""

from __future__ import annotations

import logging
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from minisom import MiniSom

logger = logging.getLogger(__name__)

BMU = Tuple[int, int]


class SOMCore:
    """SOM training, BMU assignment, and historical cluster construction."""

    def __init__(
        self,
        grid_rows: int = 10,
        grid_cols: int = 10,
        window_size: int = 30,
        sigma: float = 3.0,
        learning_rate: float = 0.5,
        num_iterations: int = 10_000,
        random_state: Optional[int] = 42,
    ) -> None:
        self.grid_rows = self._positive_int("grid_rows", grid_rows, minimum=2)
        self.grid_cols = self._positive_int("grid_cols", grid_cols, minimum=2)
        self.window_size = self._positive_int("window_size", window_size, minimum=2)
        self.num_iterations = self._positive_int(
            "num_iterations", num_iterations, minimum=1
        )

        self.sigma = float(sigma)
        self.learning_rate = float(learning_rate)
        if not np.isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("sigma must be a finite number greater than 0.")
        if (
            not np.isfinite(self.learning_rate)
            or not 0 < self.learning_rate <= 1
        ):
            raise ValueError("learning_rate must be in the interval (0, 1].")

        if random_state is not None and (
            not isinstance(random_state, (int, np.integer))
            or isinstance(random_state, bool)
        ):
            raise TypeError("random_state must be an integer or None.")

        self.random_state = (
            None if random_state is None else int(random_state)
        )

        self.som: Optional[MiniSom] = None
        self.cluster_map: Dict[BMU, List[int]] = {}
        self.training_qes: Optional[np.ndarray] = None
        self.is_trained: bool = False
        self.n_training_samples_: Optional[int] = None

    # ------------------------------------------------------------------ #
    # Public API                                                         #
    # ------------------------------------------------------------------ #

    def fit(self, X: np.ndarray) -> "SOMCore":
        """
        Initialise and train the SOM on standardised training windows.

        X must have shape (n_samples, window_size). PCA initialisation
        requires at least two training observations.
        """
        X = self._validate_X(X)

        if len(X) < 2:
            raise ValueError(
                "At least two training observations are required "
                "for PCA-based SOM initialisation."
            )

        # Clear all outputs from any previous fit before retraining.
        self.som = None
        self.cluster_map = {}
        self.training_qes = None
        self.n_training_samples_ = None
        self.is_trained = False

        self.som = MiniSom(
            x=self.grid_rows,
            y=self.grid_cols,
            input_len=self.window_size,
            sigma=self.sigma,
            learning_rate=self.learning_rate,
            neighborhood_function="gaussian",
            random_seed=self.random_state,
        )

        logger.info(
            "Initialising SOM weights via PCA (%dx%d, input=%d, "
            "sigma=%.2f, learning_rate=%.3f)...",
            self.grid_rows,
            self.grid_cols,
            self.window_size,
            self.sigma,
            self.learning_rate,
        )
        self.som.pca_weights_init(X)

        logger.info("Training SOM for %d iterations...", self.num_iterations)
        self.som.train_batch(X, self.num_iterations, verbose=False)

        self.n_training_samples_ = len(X)
        self.is_trained = True
        logger.info("SOM training complete.")
        return self

    def build_cluster_map(self, X: np.ndarray) -> Dict[BMU, List[int]]:
        """
        Assign each training window to its BMU and record its quantisation
        error. Indices in cluster_map refer to rows of X and must therefore
        align with the forward-return array supplied to the forecaster.
        """
        self._check_trained()
        X = self._validate_X(X)

        if (
            self.n_training_samples_ is not None
            and len(X) != self.n_training_samples_
        ):
            raise ValueError(
                "The number of rows supplied to build_cluster_map() must "
                "match the number of rows used in fit(). This preserves "
                "alignment between cluster indices and training targets."
            )

        cluster_map: Dict[BMU, List[int]] = defaultdict(list)
        qes = np.empty(len(X), dtype=float)

        for idx, vec in enumerate(X):
            bmu = self.som.winner(vec)
            cluster_map[bmu].append(idx)
            qes[idx] = self._quantization_error(vec, bmu)

        self.cluster_map = dict(cluster_map)
        self.training_qes = qes

        logger.info(
            "Cluster map built | %d windows -> %d / %d occupied nodes",
            len(X),
            len(self.cluster_map),
            self.grid_rows * self.grid_cols,
        )
        return self.cluster_map

    def get_bmu(self, vec: np.ndarray) -> BMU:
        """Return the BMU coordinate for one input vector."""
        self._check_trained()
        vec = self._validate_vector(vec)
        return self.som.winner(vec)

    def quantization_error(self, vec: np.ndarray) -> float:
        """Return Euclidean distance from a vector to its BMU weight vector."""
        self._check_trained()
        vec = self._validate_vector(vec)
        bmu = self.som.winner(vec)
        return self._quantization_error(vec, bmu)

    def get_weight_vector(self, bmu: BMU) -> np.ndarray:
        """Return a copy of the selected neuron's learned weight vector."""
        self._check_trained()
        row, col = self._validate_bmu(bmu)
        return self.som.get_weights()[row, col].copy()

    def u_matrix(self) -> np.ndarray:
        """Return the SOM Unified Distance Matrix."""
        self._check_trained()
        return self.som.distance_map()

    def cluster_occupancy(self) -> dict:
        """
        Summarise how many training observations were assigned to each
        occupied neuron. This is descriptive; it does not change signals.
        """
        self._check_trained()
        return {
            "total_nodes": self.grid_rows * self.grid_cols,
            "occupied_nodes": len(self.cluster_map),
            "empty_nodes": self.grid_rows * self.grid_cols - len(self.cluster_map),
            "training_samples": self.n_training_samples_,
            "counts": {
                bmu: len(indices)
                for bmu, indices in self.cluster_map.items()
            },
        }

    # ------------------------------------------------------------------ #
    # Persistence                                                        #
    # ------------------------------------------------------------------ #

    def save(self, path: str | Path) -> None:
        """Pickle the complete SOMCore object."""
        self._check_trained()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        logger.info("SOMCore saved -> %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "SOMCore":
        """Load a previously saved SOMCore object."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"SOMCore file not found: {path}")

        with open(path, "rb") as fh:
            obj = pickle.load(fh)

        if not isinstance(obj, cls):
            raise TypeError(f"Expected SOMCore, got {type(obj)}")
        if not obj.is_trained or obj.som is None:
            raise ValueError("The loaded SOMCore object is not trained.")

        logger.info("SOMCore loaded <- %s", path)
        return obj

    # ------------------------------------------------------------------ #
    # Internal helpers                                                   #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _positive_int(name: str, value: int, minimum: int = 1) -> int:
        if (
            not isinstance(value, (int, np.integer))
            or isinstance(value, bool)
        ):
            raise TypeError(f"{name} must be an integer.")
        if value < minimum:
            raise ValueError(f"{name} must be >= {minimum}.")
        return int(value)

    def _validate_X(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got {X.ndim}-D.")
        if X.shape[0] == 0:
            raise ValueError("X must contain at least one observation.")
        if X.shape[1] != self.window_size:
            raise ValueError(
                f"X has {X.shape[1]} features, but window_size is "
                f"{self.window_size}."
            )
        if not np.all(np.isfinite(X)):
            raise ValueError("X contains NaN or Inf values.")

        return X

    def _validate_vector(self, vec: np.ndarray) -> np.ndarray:
        vec = np.asarray(vec, dtype=float).reshape(-1)

        if vec.size != self.window_size:
            raise ValueError(
                f"Input vector must contain {self.window_size} values; "
                f"received {vec.size}."
            )
        if not np.all(np.isfinite(vec)):
            raise ValueError("Input vector contains NaN or Inf values.")

        return vec

    def _validate_bmu(self, bmu: BMU) -> BMU:
        if (
            not isinstance(bmu, (tuple, list))
            or len(bmu) != 2
            or any(
                not isinstance(v, (int, np.integer)) or isinstance(v, bool)
                for v in bmu
            )
        ):
            raise TypeError("bmu must be a (row, col) pair of integers.")

        row, col = int(bmu[0]), int(bmu[1])
        if not (0 <= row < self.grid_rows and 0 <= col < self.grid_cols):
            raise ValueError(
                f"BMU {(row, col)} is outside the "
                f"{self.grid_rows}x{self.grid_cols} SOM grid."
            )
        return row, col

    def _quantization_error(self, vec: np.ndarray, bmu: BMU) -> float:
        weight = self.som.get_weights()[bmu[0], bmu[1]]
        return float(np.linalg.norm(vec - weight))

    def _check_trained(self) -> None:
        if not self.is_trained or self.som is None:
            raise RuntimeError("SOMCore is not trained. Call fit() first.")

    def __repr__(self) -> str:
        status = "trained" if self.is_trained else "untrained"
        n_clusters = len(self.cluster_map)
        return (
            f"SOMCore(grid={self.grid_rows}x{self.grid_cols}, "
            f"window_size={self.window_size}, status={status}, "
            f"clusters_occupied={n_clusters})"
        )
