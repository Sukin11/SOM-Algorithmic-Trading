"""
data.py — Phase 1: Data Engineering Pipeline
-----------------------------------------------
Responsibilities
    1. Convert raw prices → daily percentage returns.
    2. Build overlapping sliding-window feature matrix.
    3. Align each window with its T+1 forward return (target).
    4. Z-score standardise using a scaler fitted on training data only.
    5. Persist the scaler so Phase 3 (live inference) uses identical scaling.

The chronological split uses a purge gap so that the forward-return targets
in the training set do not overlap with the feature period of the test set.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class DataEngineer:
    """
    Phase-1 data engineering for the SOM trading pipeline.

    The scaler is fitted on training windows only and must be reused
    (never re-fitted) when processing live data in Phase 3.

    Parameters
    ----------
    window_size : int
        Number of daily returns in each feature window.

    Attributes
    ----------
    scaler : sklearn.preprocessing.StandardScaler
        Fitted after :meth:`fit_transform` is called.
    is_fitted : bool
        True once :meth:`fit_transform` has been called successfully.
    """

    def __init__(self, window_size: int = 30) -> None:
        if not isinstance(window_size, (int, np.integer)) or isinstance(window_size, bool):
            raise TypeError("window_size must be an integer.")
        if window_size < 2:
            raise ValueError("window_size must be >= 2.")

        self.window_size = int(window_size)
        self.scaler: Optional[StandardScaler] = None
        self.is_fitted: bool = False

    # ------------------------------------------------------------------ #
    #  Public API                                                        #
    # ------------------------------------------------------------------ #

    def fit_transform(
        self,
        prices: np.ndarray,
        train_ratio: float = 0.80,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Convert prices into scaled windows and aligned T+1 forward returns.

        Parameters
        ----------
        prices : np.ndarray, shape (T,)
            Raw daily closing prices in chronological order.
        train_ratio : float
            Fraction of candidate windows used to determine the
            chronological training boundary. A purge gap is then removed
            from the end of the training segment.

        Returns
        -------
        X_train : np.ndarray, shape (n_train, window_size)
            Standardised training feature windows.
        y_train : np.ndarray, shape (n_train,)
            T+1 forward returns aligned with X_train.
        X_test : np.ndarray, shape (n_test, window_size)
            Standardised test feature windows.
        y_test : np.ndarray, shape (n_test,)
            T+1 forward returns aligned with X_test.

        Notes
        -----
        If the first test window starts at return index `split`, the final
        retained training target is strictly before `split`. This prevents
        a training target return from appearing in the first test feature
        window. The intervening candidate windows are purged.
        """
        prices = self._validate_prices(prices)

        if not np.isscalar(train_ratio) or not np.isfinite(train_ratio):
            raise ValueError("train_ratio must be a finite number.")
        if not 0.0 < train_ratio < 1.0:
            raise ValueError("train_ratio must be strictly between 0 and 1.")

        returns = self._compute_returns(prices)
        X_raw, y = self._build_windows(returns)

        # Establish the chronological boundary using all valid candidate
        # windows. The windows between train_end and split are purged.
        split = int(len(X_raw) * train_ratio)
        train_end = split - self.window_size

        if train_end < 10:
            raise ValueError(
                f"Only {train_end} training windows remain after purging. "
                "At least 10 are required. Supply more data, reduce "
                "window_size, or adjust train_ratio."
            )

        if split >= len(X_raw):
            raise ValueError(
                "The test set is empty. Supply more data or increase train_ratio."
            )

        X_train_raw = X_raw[:train_end]
        y_train = y[:train_end]

        X_test_raw = X_raw[split:]
        y_test = y[split:]

        if len(X_test_raw) == 0:
            raise ValueError("The test set is empty after the chronological split.")

        # Fit the scaler on training data ONLY.
        self.scaler = StandardScaler()
        X_train = self.scaler.fit_transform(X_train_raw)
        X_test = self.scaler.transform(X_test_raw)

        self.is_fitted = True

        purged = split - train_end
        logger.info(
            "DataEngineer fitted | prices=%d returns=%d windows=%d "
            "train=%d purged=%d test=%d",
            len(prices),
            len(returns),
            len(X_raw),
            len(X_train),
            purged,
            len(X_test),
        )

        return X_train, y_train, X_test, y_test

    def transform_live(self, live_prices: np.ndarray) -> np.ndarray:
        """
        Scale the most-recent window using the training scaler.

        Parameters
        ----------
        live_prices : np.ndarray
            At least ``window_size + 1`` recent closing prices.

        Returns
        -------
        np.ndarray, shape (1, window_size)
            Scaled feature vector ready for SOM inference.
        """
        self._check_fitted()
        live_prices = self._validate_prices(
            live_prices, min_len=self.window_size + 1
        )

        returns = self._compute_returns(live_prices)
        live_window = returns[-self.window_size:].reshape(1, -1)
        scaled = self.scaler.transform(live_window)

        logger.debug("Live window scaled — shape %s", scaled.shape)
        return scaled

    def get_returns(self, prices: np.ndarray) -> np.ndarray:
        """
        Compute simple percentage returns from a price series.

        Parameters
        ----------
        prices : np.ndarray, shape (T,)

        Returns
        -------
        np.ndarray, shape (T-1,)
        """
        prices = self._validate_prices(prices)
        return self._compute_returns(prices)

    # ------------------------------------------------------------------ #
    #  Persistence                                                       #
    # ------------------------------------------------------------------ #

    def save_scaler(self, path: str | Path) -> None:
        """Pickle the fitted scaler to *path*."""
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "wb") as fh:
            pickle.dump(self.scaler, fh)

        logger.info("Scaler saved → %s", path)

    def load_scaler(self, path: str | Path) -> None:
        """Restore a previously saved scaler from *path*."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Scaler file not found: {path}")

        with open(path, "rb") as fh:
            self.scaler = pickle.load(fh)

        self.is_fitted = True
        logger.info("Scaler loaded ← %s", path)

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                  #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _compute_returns(prices: np.ndarray) -> np.ndarray:
        """Calculate r_t = (P_t - P_{t-1}) / P_{t-1}."""
        return np.diff(prices) / prices[:-1]

    def _build_windows(
        self, returns: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build all valid overlapping windows and their next-return targets.

        For a return series of length L and window size ws:
            X_i = [r_i, ..., r_(i+ws-1)]
            y_i = r_(i+ws)

        There are L - ws valid windows because the final valid window ends
        at return index L-2 and uses return L-1 as its target.
        """
        returns = np.asarray(returns, dtype=float)
        if returns.ndim != 1:
            raise ValueError("returns must be a 1-D array.")

        ws = self.window_size
        L = len(returns)
        n_windows = L - ws

        if n_windows <= 0:
            raise ValueError(
                f"Not enough data to form a window and its T+1 target. "
                f"Need at least {ws + 1} returns, got {L}."
            )

        X = np.stack(
            [returns[i:i + ws] for i in range(n_windows)],
            axis=0,
        )
        y = returns[ws:].copy()

        return X, y

    @staticmethod
    def _validate_prices(
        prices: np.ndarray, min_len: int = 3
    ) -> np.ndarray:
        prices = np.asarray(prices, dtype=float)

        if prices.ndim != 1:
            raise ValueError("prices must be a 1-D array.")
        if len(prices) < min_len:
            raise ValueError(
                f"prices must have at least {min_len} elements, got {len(prices)}."
            )
        if not np.all(np.isfinite(prices)):
            raise ValueError("prices contain NaN or Inf values.")
        if np.any(prices <= 0):
            raise ValueError("All prices must be positive (> 0).")

        return prices

    def _check_fitted(self) -> None:
        if not self.is_fitted or self.scaler is None:
            raise RuntimeError(
                "DataEngineer is not fitted. Call fit_transform() first "
                "or load a scaler with load_scaler()."
            )

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "unfitted"
        return f"DataEngineer(window_size={self.window_size}, status={status})"
