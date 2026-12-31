"""Recipe 5.8: Commercial HVAC rolling-horizon pre-cooling MPC with soft comfort slacks."""

import numpy as np
from pydantic import BaseModel
from scipy.optimize import linprog


class HVACMPCResult(BaseModel):
    status: str
    total_energy_cost_nzd: float
    total_cooling_kwh: float
    max_comfort_violation_c: float
    zone_temp_c: list[float]
    cooling_elec_kw: list[float]


def solve_hvac_mpc_step(
    t_init_c: float,
    t_out_forecast_c: list[float],
    q_sol_forecast_kw: list[float],
    q_int_forecast_kw: list[float],
    tariff_nzd_kwh: list[float],
    t_min_c: list[float],
    t_max_c: list[float],
    r_eff_c_per_kw: float = 1.5,
    c_eff_kwh_per_c: float = 45.0,
    solar_factor: float = 0.25,
    cop: float = 3.2,
    p_cool_max_kw: float = 25.0,
    comfort_penalty_nzd_per_c: float = 50.0,
    dt_h: float = 1.0,
) -> tuple[float, float]:
    """Solve one receding-horizon HVAC cooling MPC step using SciPy HiGHS."""
    H = len(tariff_nzd_kwh)
    a = 1.0 - dt_h / (r_eff_c_per_kw * c_eff_kwh_per_c)
    b = -(dt_h * cop) / c_eff_kwh_per_c

    t_out = np.asarray(t_out_forecast_c, dtype=float)
    q_sol = np.asarray(q_sol_forecast_kw, dtype=float)
    q_int = np.asarray(q_int_forecast_kw, dtype=float)
    w = (dt_h / c_eff_kwh_per_c) * (t_out / r_eff_c_per_kw + solar_factor * q_sol + q_int)

    t_free = np.zeros(H, dtype=float)
    M = np.zeros((H, H), dtype=float)
    for k in range(H):
        prev_free = t_init_c if k == 0 else t_free[k - 1]
        t_free[k] = a * prev_free + w[k]
        for j in range(k + 1):
            M[k, j] = (a ** (k - j)) * b

    c = np.concatenate(
        [
            np.asarray(tariff_nzd_kwh, dtype=float) * dt_h,
            np.full(H, comfort_penalty_nzd_per_c),
            np.full(H, comfort_penalty_nzd_per_c),
        ]
    )
    bounds = [(0.0, p_cool_max_kw)] * H + [(0.0, None)] * (2 * H)

    eye_H = np.eye(H)
    zeros_H = np.zeros((H, H))
    A_ub = np.vstack([np.hstack([M, -eye_H, zeros_H]), np.hstack([-M, zeros_H, -eye_H])])
    b_ub = np.concatenate(
        [
            np.asarray(t_max_c, dtype=float) - t_free,
            t_free - np.asarray(t_min_c, dtype=float),
        ]
    )

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return 0.0, float(t_free[0])

    u0 = float(res.x[0])
    t_next = float(a * t_init_c + b * u0 + w[0])
    return u0, t_next


def simulate_hvac_mpc(
    t_init_c: float,
    t_out_c: list[float],
    q_sol_kw: list[float],
    q_int_kw: list[float],
    tariffs: list[float],
    t_min_c: list[float],
    t_max_c: list[float],
    horizon: int = 24,
    **kwargs,
) -> HVACMPCResult:
    """Run a full closed-loop rolling-horizon HVAC pre-cooling MPC simulation."""
    t_curr = float(t_init_c)
    t_hist: list[float] = [round(t_curr, 2)]
    u_hist: list[float] = []
    tot_cost = 0.0
    max_viol = 0.0
    dt_h = float(kwargs.get("dt_h", 1.0))

    for k in range(len(tariffs)):
        end = min(k + horizon, len(tariffs))
        u_cmd, t_next = solve_hvac_mpc_step(
            t_init_c=t_curr,
            t_out_forecast_c=t_out_c[k:end],
            q_sol_forecast_kw=q_sol_kw[k:end],
            q_int_forecast_kw=q_int_kw[k:end],
            tariff_nzd_kwh=tariffs[k:end],
            t_min_c=t_min_c[k:end],
            t_max_c=t_max_c[k:end],
            **kwargs,
        )
        u_hist.append(round(u_cmd, 2))
        tot_cost += tariffs[k] * u_cmd * dt_h
        max_viol = max(max_viol, max(0.0, t_next - t_max_c[k], t_min_c[k] - t_next))
        t_curr = t_next
        t_hist.append(round(t_curr, 2))

    return HVACMPCResult(
        status="optimal",
        total_energy_cost_nzd=round(tot_cost, 2),
        total_cooling_kwh=round(sum(u_hist) * dt_h, 2),
        max_comfort_violation_c=round(max_viol, 3),
        zone_temp_c=t_hist,
        cooling_elec_kw=u_hist,
    )
