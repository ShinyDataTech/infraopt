"""Recipes 5.7 & 5.7b: 1R1C thermal zone calibration, holdout validation & mass sensitivity."""

import numpy as np
from pydantic import BaseModel
from scipy.optimize import least_squares


class RCCalibrationResult(BaseModel):
    status: str
    r_eff_c_per_kw: float
    c_eff_kwh_per_c: float
    solar_gain_factor: float
    tau_hours: float
    train_rmse_c: float
    train_mae_c: float
    predicted_temp_c: list[float]


class ThermalMassCurve(BaseModel):
    label: str
    c_eff_kwh_per_c: float
    tau_hours: float
    temp_coastdown_c: list[float]
    peak_temp_c: float


class RCValidationReport(BaseModel):
    full_fit: RCCalibrationResult
    split_hour: int
    holdout_train_rmse_c: float
    holdout_test_rmse_c: float
    holdout_predicted_c: list[float]
    mass_curves: list[ThermalMassCurve]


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
    err = pred_opt - y_obs
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))

    return RCCalibrationResult(
        status="calibrated" if res.success else str(res.message),
        r_eff_c_per_kw=round(r_opt, 4),
        c_eff_kwh_per_c=round(c_opt, 2),
        solar_gain_factor=round(s_opt, 4),
        tau_hours=round(r_opt * c_opt, 2),
        train_rmse_c=round(rmse, 3),
        train_mae_c=round(mae, 3),
        predicted_temp_c=[round(float(v), 2) for v in pred_opt],
    )


def validate_1r1c_and_precool_sensitivity(
    t_zone_measured_c: list[float],
    t_out_c: list[float],
    q_sol_kw: list[float],
    q_int_kw: list[float],
    q_hvac_kw: list[float],
    split_hour: int = 16,
    dt_h: float = 1.0,
) -> RCValidationReport:
    """Perform train/holdout validation and thermal-mass pre-cooling coast-down sweep."""
    full_fit = calibrate_1r1c_zone(
        t_zone_measured_c, t_out_c, q_sol_kw, q_int_kw, q_hvac_kw, dt_h=dt_h
    )
    tr_fit = calibrate_1r1c_zone(
        t_zone_measured_c[:split_hour],
        t_out_c[:split_hour],
        q_sol_kw[:split_hour],
        q_int_kw[:split_hour],
        q_hvac_kw[:split_hour],
        dt_h=dt_h,
    )
    y_all = np.asarray(t_zone_measured_c, dtype=float)
    pred_all = simulate_1r1c(
        float(y_all[0]),
        np.asarray(t_out_c, dtype=float),
        np.asarray(q_sol_kw, dtype=float),
        np.asarray(q_int_kw, dtype=float),
        np.asarray(q_hvac_kw, dtype=float),
        tr_fit.r_eff_c_per_kw,
        tr_fit.c_eff_kwh_per_c,
        tr_fit.solar_gain_factor,
        dt_h,
    )
    test_rmse = float(np.sqrt(np.mean((pred_all[split_hour:] - y_all[split_hour:]) ** 2)))

    # Coast-down test: uncooled afternoon starting from 20.5 C across Light/Medium/Heavy mass
    t_out_hot = np.asarray(t_out_c[10:20], dtype=float)
    q_sol_hot = np.asarray(q_sol_kw[10:20], dtype=float)
    q_int_hot = np.asarray(q_int_kw[10:20], dtype=float)
    q_zero = np.zeros_like(t_out_hot)
    mass_curves: list[ThermalMassCurve] = []
    for label, c_val in [
        ("Lightweight Curtain Wall", 18.0),
        ("Medium Office (Calibrated)", full_fit.c_eff_kwh_per_c),
        ("Heavy Exposed Concrete", 85.0),
    ]:
        traj = simulate_1r1c(
            20.5, t_out_hot, q_sol_hot, q_int_hot, q_zero,
            full_fit.r_eff_c_per_kw, c_val, full_fit.solar_gain_factor, dt_h,
        )
        mass_curves.append(
            ThermalMassCurve(
                label=label,
                c_eff_kwh_per_c=round(c_val, 2),
                tau_hours=round(full_fit.r_eff_c_per_kw * c_val, 1),
                temp_coastdown_c=[round(float(v), 2) for v in traj],
                peak_temp_c=round(float(np.max(traj)), 2),
            )
        )

    return RCValidationReport(
        full_fit=full_fit,
        split_hour=split_hour,
        holdout_train_rmse_c=tr_fit.train_rmse_c,
        holdout_test_rmse_c=round(test_rmse, 3),
        holdout_predicted_c=[round(float(v), 2) for v in pred_all],
        mass_curves=mass_curves,
    )
