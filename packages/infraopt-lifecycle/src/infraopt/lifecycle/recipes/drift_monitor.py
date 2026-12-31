"""Recipe 6.9: Digital-twin residual anomaly detector and SPC/EWMA safe-fallback gate."""

import numpy as np
from pydantic import BaseModel


class DriftMonitorResult(BaseModel):
    status: str  # "healthy" | "warning" | "fallback_triggered"
    baseline_mean_err: float
    baseline_std_err: float
    latest_residual: float
    max_abs_zscore: float
    latest_ewma_err: float
    anomaly_indices: list[int]
    stuck_sensor_detected: bool
    retrain_recommended: bool
    safe_fallback_active: bool


def monitor_digital_twin_drift(
    y_observed: list[float],
    y_predicted: list[float],
    baseline_mean_err: float = 0.0,
    baseline_std_err: float = 1.0,
    z_threshold: float = 3.0,
    ewma_alpha: float = 0.2,
    ewma_drift_threshold: float = 2.0,
    stuck_window: int = 5,
    stuck_tol: float = 1e-6,
) -> DriftMonitorResult:
    """Detect point anomalies, EWMA mean drift, and stuck sensors on a digital-twin stream."""
    obs = np.asarray(y_observed, dtype=float)
    pred = np.asarray(y_predicted, dtype=float)
    if len(obs) != len(pred) or len(obs) == 0:
        raise ValueError("y_observed and y_predicted must be non-empty and have equal length.")

    std_safe = max(baseline_std_err, 1e-6)
    residuals = obs - pred
    z_scores = np.abs((residuals - baseline_mean_err) / std_safe)
    anomaly_idx = [int(i) for i in np.where(z_scores > z_threshold)[0]]

    ewma = float(residuals[0])
    for r in residuals[1:]:
        ewma = ewma_alpha * float(r) + (1.0 - ewma_alpha) * ewma

    stuck = False
    if len(obs) >= stuck_window:
        stuck = float(np.std(obs[-stuck_window:])) <= stuck_tol

    drift_tripped = abs(ewma - baseline_mean_err) > ewma_drift_threshold
    anomaly_tripped = len(anomaly_idx) > 0

    if stuck or drift_tripped:
        status = "fallback_triggered"
        retrain = drift_tripped and not stuck
        fallback = True
    elif anomaly_tripped:
        status = "warning"
        retrain = False
        fallback = False
    else:
        status = "healthy"
        retrain = False
        fallback = False

    return DriftMonitorResult(
        status=status,
        baseline_mean_err=round(baseline_mean_err, 4),
        baseline_std_err=round(std_safe, 4),
        latest_residual=round(float(residuals[-1]), 4),
        max_abs_zscore=round(float(np.max(z_scores)), 3),
        latest_ewma_err=round(ewma, 4),
        anomaly_indices=anomaly_idx,
        stuck_sensor_detected=stuck,
        retrain_recommended=retrain,
        safe_fallback_active=fallback,
    )
