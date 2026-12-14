"""
inference.py — Phase 3: Live Inference & Risk Management
---------------------------------------------------------
Responsibilities
    1. Accept a live price series and transform the current return window
       with the scaler fitted on the training period.
    2. Find its Best Matching Unit (BMU) on the trained SOM.
    3. Compute the quantization error (QE).
    4. Apply the anomaly gate and halt forecasting when QE is too high.
    5. Return the BMU coordinate when the risk gate passes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .data import DataEngineer
from .som import SOMCore

logger = logging.getLogger(__name__)

BMU = Tuple[int, int]


@dataclass
class InferenceResult:
    """Output of :meth:`LiveInference.run`."""

    status: str
    bmu: Optional[BMU]
    quantization_error: float
    anomaly_threshold: float
    live_vector: np.ndarray
    message: str

    @property
    def is_ok(self) -> bool:
        return self.status == "OK"

    def __repr__(self) -> str:
        return (
            f"InferenceResult(status={self.status!r}, bmu={self.bmu}, "
            f"QE={self.quantization_error:.4f}, "
            f"threshold={self.anomaly_threshold:.4f})"
        )


class LiveInference:
    """Live inference and QE-based anomaly gate for a trained SOM."""

    def __init__(
        self,
        data_engineer: DataEngineer,
        som_core: SOMCore,
        anomaly_threshold: float,
    ) -> None:
        if not isinstance(data_engineer, DataEngineer):
            raise TypeError("data_engineer must be a DataEngineer instance.")
        if not isinstance(som_core, SOMCore):
            raise TypeError("som_core must be a SOMCore instance.")
        if not data_engineer.is_fitted:
            raise RuntimeError("data_engineer must be fitted before use.")
        if not som_core.is_trained:
            raise RuntimeError("som_core must be trained before use.")
        if data_engineer.window_size != som_core.window_size:
            raise ValueError(
                "DataEngineer and SOMCore window sizes must match; got "
                f"{data_engineer.window_size} and {som_core.window_size}."
            )

        threshold = float(anomaly_threshold)
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError(
                "anomaly_threshold must be a finite, non-negative number."
            )

        self.data_engineer = data_engineer
        self.som_core = som_core
        self.anomaly_threshold = threshold

    def run(self, live_prices: np.ndarray) -> InferenceResult:
        """Transform live prices, identify the BMU, and apply the QE gate."""
        # DataEngineer applies the training-fitted scaler; it must not fit a
        # new scaler on the live observations.
        live_vec = self.data_engineer.transform_live(live_prices)
        flat_vec = np.asarray(live_vec, dtype=float).reshape(-1)

        if flat_vec.size != self.som_core.window_size:
            raise RuntimeError(
                "The transformed live vector does not match the SOM input size."
            )
        if not np.all(np.isfinite(flat_vec)):
            raise ValueError("The transformed live vector contains NaN or Inf.")

        bmu = self.som_core.get_bmu(flat_vec)

        # Use the already identified BMU to avoid searching the SOM a second
        # time merely to calculate QE.
        weight = self.som_core.get_weight_vector(bmu)
        qe = float(np.linalg.norm(flat_vec - weight))
        if not np.isfinite(qe):
            raise RuntimeError("SOM produced a non-finite quantization error.")

        if qe > self.anomaly_threshold:
            msg = (
                "SYSTEM HALTED: Unprecedented Market Regime (High QE). "
                f"QE={qe:.4f} > threshold={self.anomaly_threshold:.4f}"
            )
            logger.warning(msg)
            return InferenceResult(
                status="HALTED",
                bmu=None,
                quantization_error=qe,
                anomaly_threshold=self.anomaly_threshold,
                live_vector=flat_vec,
                message=msg,
            )

        msg = (
            f"BMU={bmu}, QE={qe:.4f} "
            f"(threshold={self.anomaly_threshold:.4f}). Proceeding to forecast."
        )
        logger.info(msg)
        return InferenceResult(
            status="OK",
            bmu=bmu,
            quantization_error=qe,
            anomaly_threshold=self.anomaly_threshold,
            live_vector=flat_vec,
            message=msg,
        )

    @classmethod
    def set_threshold_from_training(
        cls,
        data_engineer: DataEngineer,
        som_core: SOMCore,
        percentile: float = 95.0,
    ) -> float:
        """Calculate the QE threshold from training observations only."""
        if not isinstance(data_engineer, DataEngineer):
            raise TypeError("data_engineer must be a DataEngineer instance.")
        if not data_engineer.is_fitted:
            raise RuntimeError("data_engineer must be fitted before use.")
        if not isinstance(som_core, SOMCore):
            raise TypeError("som_core must be a SOMCore instance.")
        if not som_core.is_trained:
            raise RuntimeError("som_core must be trained before use.")
        if data_engineer.window_size != som_core.window_size:
            raise ValueError(
                "DataEngineer and SOMCore window sizes must match."
            )

        percentile = float(percentile)
        if not np.isfinite(percentile) or not 0.0 < percentile < 100.0:
            raise ValueError("percentile must be finite and between 0 and 100.")

        qes = som_core.training_qes
        if qes is None:
            raise RuntimeError(
                "som_core.training_qes is None. Call "
                "SOMCore.build_cluster_map() before auto-thresholding."
            )

        qes = np.asarray(qes, dtype=float)
        if qes.ndim != 1 or qes.size == 0:
            raise ValueError("Training quantization errors must be a non-empty 1-D array.")
        if not np.all(np.isfinite(qes)) or np.any(qes < 0):
            raise ValueError(
                "Training quantization errors must be finite and non-negative."
            )

        threshold = float(np.percentile(qes, percentile))
        logger.info(
            "Anomaly threshold set to %.6f (%.1fth percentile of training QEs).",
            threshold,
            percentile,
        )
        return threshold

    def __repr__(self) -> str:
        return (
            f"LiveInference(window_size={self.data_engineer.window_size}, "
            f"anomaly_threshold={self.anomaly_threshold:.4f})"
        )
