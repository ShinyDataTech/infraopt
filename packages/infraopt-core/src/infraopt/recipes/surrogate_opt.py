"""Recipe 12.2: Surrogate-assisted optimization (GPR + LCB infill) coupled with QP Safety Shield."""

import numpy as np
from pydantic import BaseModel
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from infraopt.recipes.safe_ai_shield import ShieldResult, project_safe_action


class SurrogateOptResult(BaseModel):
    n_init: int
    n_infill: int
    best_observed_x: float
    best_observed_y: float
    predicted_opt_x: float
    predicted_opt_y: float
    true_opt_x: float
    true_opt_y: float
    sample_x: list[float]
    sample_y: list[float]
    best_so_far_y: list[float]
    grid_x: list[float]
    gp_mean: list[float]
    gp_std: list[float]
    true_grid_y: list[float]
    shield_check: ShieldResult


def _true_pump_specific_energy(speed_ratio: np.ndarray) -> np.ndarray:
    """Synthetic hydraulic simulator: specific energy (kWh/m3) vs. impeller speed ratio."""
    s = np.asarray(speed_ratio, dtype=float)
    return 0.285 + 1.65 * ((s - 0.82) ** 2) + 0.045 * np.sin(9.0 * (s - 0.6))


def run_surrogate_assisted_optimization(
    n_init: int = 8,
    n_infill: int = 8,
    kappa: float = 1.6,
    seed: int = 42,
    safe_speed_min: float = 0.65,
    safe_speed_max: float = 0.88,
) -> SurrogateOptResult:
    """Fit a GPR surrogate, run active LCB infill, and pass final setpoint through QP Shield."""
    rng = np.random.default_rng(seed)
    x_lo, x_hi = 0.60, 1.00
    grid_x = np.linspace(x_lo, x_hi, 121)
    true_grid = _true_pump_specific_energy(grid_x)
    true_best_idx = int(np.argmin(true_grid))

    X_obs = np.linspace(x_lo + 0.01, x_hi - 0.01, n_init)
    y_obs = _true_pump_specific_energy(X_obs) + rng.normal(0.0, 0.004, size=n_init)

    kernel = ConstantKernel(1.0) * RBF(length_scale=0.10, length_scale_bounds=(0.03, 2.0)) + WhiteKernel(
        noise_level=1e-4, noise_level_bounds=(1e-6, 1e-2)
    )

    for _ in range(n_infill):
        gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=3, random_state=seed)
        gp.fit(X_obs.reshape(-1, 1), y_obs)
        mu, std = gp.predict(grid_x.reshape(-1, 1), return_std=True)
        # Lower Confidence Bound acquisition (minimization)
        lcb = mu - kappa * std
        next_idx = int(np.argmin(lcb))
        x_next = float(grid_x[next_idx])
        # Avoid exact duplicates
        if np.min(np.abs(X_obs - x_next)) < 1e-3:
            order = np.argsort(lcb)
            for cand_i in order:
                if np.min(np.abs(X_obs - grid_x[cand_i])) >= 1e-3:
                    x_next = float(grid_x[cand_i])
                    break
        y_next = float(_true_pump_specific_energy(np.array([x_next]))[0] + rng.normal(0.0, 0.004))
        X_obs = np.append(X_obs, x_next)
        y_obs = np.append(y_obs, y_next)

    gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=3, random_state=seed)
    gp.fit(X_obs.reshape(-1, 1), y_obs)
    mu, std = gp.predict(grid_x.reshape(-1, 1), return_std=True)
    pred_best_idx = int(np.argmin(mu))
    obs_best_idx = int(np.argmin(y_obs))

    # Couple recommended speed ratio with Recipe 12.1 QP safety shield (cavitation protection)
    raw_rec = [float(grid_x[pred_best_idx]), 0.68]
    shield_res = project_safe_action(
        raw_action=raw_rec,
        lower_bounds=[safe_speed_min, 0.35],
        upper_bounds=[safe_speed_max, 0.85],
        max_total_sum=1.55,
    )

    best_so_far = np.minimum.accumulate(y_obs).tolist()
    return SurrogateOptResult(
        n_init=n_init,
        n_infill=n_infill,
        best_observed_x=round(float(X_obs[obs_best_idx]), 4),
        best_observed_y=round(float(y_obs[obs_best_idx]), 4),
        predicted_opt_x=round(float(grid_x[pred_best_idx]), 4),
        predicted_opt_y=round(float(mu[pred_best_idx]), 4),
        true_opt_x=round(float(grid_x[true_best_idx]), 4),
        true_opt_y=round(float(true_grid[true_best_idx]), 4),
        sample_x=[round(float(v), 4) for v in X_obs],
        sample_y=[round(float(v), 4) for v in y_obs],
        best_so_far_y=[round(float(v), 4) for v in best_so_far],
        grid_x=[round(float(v), 4) for v in grid_x],
        gp_mean=[round(float(v), 5) for v in mu],
        gp_std=[round(float(v), 5) for v in std],
        true_grid_y=[round(float(v), 5) for v in true_grid],
        shield_check=shield_res,
    )
