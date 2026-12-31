"""Recipe 5.7: 1R1C thermal zone parameter calibration via nonlinear least squares."""

import numpy as np
from pydantic import BaseModel
from scipy.optimize import least_squares


class RCCalibrationResult(BaseModel):
    status: str
    r_eff_c_per_kw: float
    c_eff_kwh_per_c: float
    solar_gain_factor: float
    train_rmse_c: float
    predicted_temp_c: list[float]


def simulate_1r1c(
    t_init_c: float,
    t_out_c: np.ndarray,
    q_sol_kw: np.ndarray,
    q_int_kw: np.ndarray,
    q_hvac_kw: np.ndarray,
    r_eff: float,
    c_eff: float,
    solar_factor: float,
    dt_h: float = 1.0,
) -> np.ndarray:
    """Simulate a 1R1C thermal zone trajectory over a telemetry sequence."""
    n = len(t_out_c)
    t_pred = np.zeros(n, dtype=float)
    t_curr = float(t_init_c)
    inv_rc = dt_h / (max(c_eff, 1e-4) * max(r_eff, 1e-4))
    inv_c = dt_h / max(c_eff, 1e-4)
    for k in range(n):
        t_pred[k] = t_curr
        d_t = inv_rc * (t_out_c[k] - t_curr) + inv_c * (
            solar_factor * q_sol_kw[k] + q_int_kw[k] + q_hvac_kw[k]
        )
        t_curr = t_curr + d_t
    return t_pred


def calibrate_1r1c_zone(
    t_zone_measured_c: list[float],
    t_out_c: list[float],
    q_sol_kw: list[float],
    q_int_kw: list[float],
    q_hvac_kw: list[float],
    dt_h: float = 1.0,
) -> RCCalibrationResult:
    """Calibrate effective resistance (R), capacitance (C), and solar gain factor."""
    y_obs = np.asarray(t_zone_measured_c, dtype=float)
    t_out = np.asarray(t_out_c, dtype=float)
    q_sol = np.asarray(q_sol_kw, dtype=float)
    q_int = np.asarray(q_int_kw, dtype=float)
    q_hvac = np.asarray(q_hvac_kw, dtype=float)

    x0 = np.array([1.5, 45.0, 0.25], dtype=float)
    lb = np.array([0.05, 2.0, 0.0], dtype=float)
    ub = np.array([20.0, 1000.0, 2.0], dtype=float)

    def residuals(x: np.ndarray) -> np.ndarray:
        pred = simulate_1r1c(
            float(y_obs[0]), t_out, q_sol, q_int, q_hvac, float(x[0]), float(x[1]), float(x[2]), dt_h
        )
        return pred - y_obs

    res = least_squares(residuals, x0, bounds=(lb, ub), method="trf")
    r_opt, c_opt, s_opt = [float(v) for v in res.x]
    pred_opt = simulate_1r1c(
        float(y_obs[0]), t_out, q_sol, q_int, q_hvac, r_opt, c_opt, s_opt, dt_h
    )
    rmse = float(np.sqrt(np.mean((pred_opt - y_obs) ** 2)))

    return RCCalibrationResult(
        status="calibrated" if res.success else str(res.message),
        r_eff_c_per_kw=round(r_opt, 4),
        c_eff_kwh_per_c=round(c_opt, 2),
        solar_gain_factor=round(s_opt, 4),
        train_rmse_c=round(rmse, 3),
        predicted_temp_c=[round(float(v), 2) for v in pred_opt],
    )
