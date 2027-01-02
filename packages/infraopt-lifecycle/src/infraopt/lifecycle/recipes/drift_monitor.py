"""Recipe 6.9 & 6.9b: Digital-twin residual anomaly detector, SPC/EWMA gate & regime sweep."""

import numpy as np
import pandas as pd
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


class RegimeEvaluationPoint(BaseModel):
    regime_name: str
    result: DriftMonitorResult
    ewma_trace: list[float]


class EwmaThresholdPoint(BaseModel):
    ewma_threshold: float
    healthy_false_alarm: bool
    drift_detection_step: int | None
    detection_lag_steps: int | None


class DriftRegimeSuiteReport(BaseModel):
    regimes: list[RegimeEvaluationPoint]
    threshold_sweep: list[EwmaThresholdPoint]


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


def _ewma_series(obs: list[float], pred: list[float], alpha: float) -> list[float]:
    res = [o - p for o, p in zip(obs, pred, strict=True)]
    out = [round(res[0], 4)]
    e = res[0]
    for r in res[1:]:
        e = alpha * r + (1.0 - alpha) * e
        out.append(round(e, 4))
    return out


def simulate_digital_twin_regimes_and_roc(
    telemetry_df: pd.DataFrame,
    baseline_std_err: float = 0.5,
    ewma_alpha: float = 0.2,
    drift_onset_step: int = 16,
    thresholds: tuple[float, ...] = (0.4, 0.75, 1.0, 1.5, 2.0, 3.0),
) -> DriftRegimeSuiteReport:
    """Recipe 6.9b: Evaluate 4 telemetry regimes & sweep EWMA threshold lag vs. false alarms."""
    pred = telemetry_df["predicted"].tolist()
    cols = [
        ("healthy", "healthy_obs"),
        ("point_spike", "point_spike_obs"),
        ("gradual_drift", "gradual_drift_obs"),
        ("stuck_sensor", "stuck_sensor_obs"),
    ]
    regimes: list[RegimeEvaluationPoint] = []
    for label, col in cols:
        obs = telemetry_df[col].tolist()
        res = monitor_digital_twin_drift(
            obs, pred, baseline_mean_err=0.0, baseline_std_err=baseline_std_err, ewma_alpha=ewma_alpha
        )
        regimes.append(
            RegimeEvaluationPoint(
                regime_name=label,
                result=res,
                ewma_trace=_ewma_series(obs, pred, ewma_alpha),
            )
        )

    h_ewma = regimes[0].ewma_trace
    d_ewma = regimes[2].ewma_trace
    sweep: list[EwmaThresholdPoint] = []
    for thr in thresholds:
        fa = any(abs(v) > thr for v in h_ewma)
        det = next((i for i, v in enumerate(d_ewma) if i >= drift_onset_step and abs(v) > thr), None)
        lag = (det - drift_onset_step) if det is not None else None
        sweep.append(
            EwmaThresholdPoint(
                ewma_threshold=thr,
                healthy_false_alarm=fa,
                drift_detection_step=det,
                detection_lag_steps=lag,
            )
        )

    return DriftRegimeSuiteReport(regimes=regimes, threshold_sweep=sweep)
