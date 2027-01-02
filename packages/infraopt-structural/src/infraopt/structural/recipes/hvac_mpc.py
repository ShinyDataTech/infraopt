"""Recipes 5.8 & 5.8b: Commercial HVAC pre-cooling MPC vs. deadband thermostat & band sweep."""

import numpy as np
from pydantic import BaseModel
from scipy.optimize import linprog


class HVACMPCResult(BaseModel):
    status: str
    total_energy_cost_dollar: float
    total_cooling_kwh: float
    max_comfort_violation_c: float
    zone_temp_c: list[float]
    cooling_elec_kw: list[float]


class ComfortBandPoint(BaseModel):
    band_half_width_c: float
    total_energy_cost_dollar: float
    total_cooling_kwh: float
    max_comfort_violation_c: float


class HVACComparisonResult(BaseModel):
    mpc_perfect: HVACMPCResult
    mpc_noisy: HVACMPCResult
    thermostat_cost_dollar: float
    thermostat_cooling_kwh: float
    thermostat_temp_c: list[float]
    thermostat_cool_kw: list[float]
    savings_vs_thermostat_dollar: float
    savings_pct: float
    band_sweep: list[ComfortBandPoint]


def solve_hvac_mpc_step(
    t_init_c: float,
    t_out_forecast_c: list[float],
    q_sol_forecast_kw: list[float],
    q_int_forecast_kw: list[float],
    tariff_dollar_kwh: list[float],
    t_min_c: list[float],
    t_max_c: list[float],
    r_eff_c_per_kw: float = 1.5,
    c_eff_kwh_per_c: float = 45.0,
    solar_factor: float = 0.25,
    cop: float = 3.2,
    p_cool_max_kw: float = 25.0,
    comfort_penalty_dollar_per_c: float = 50.0,
    dt_h: float = 1.0,
) -> tuple[float, float]:
    """Solve one receding-horizon HVAC cooling MPC step using SciPy HiGHS."""
    H = len(tariff_dollar_kwh)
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
            np.asarray(tariff_dollar_kwh, dtype=float) * dt_h,
            np.full(H, comfort_penalty_dollar_per_c),
            np.full(H, comfort_penalty_dollar_per_c),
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
    forecast_t_out_c: list[float] | None = None,
    forecast_q_sol_kw: list[float] | None = None,
    horizon: int = 24,
    **kwargs,
) -> HVACMPCResult:
    """Run a full closed-loop rolling-horizon HVAC pre-cooling MPC simulation."""
    f_out = forecast_t_out_c if forecast_t_out_c is not None else t_out_c
    f_sol = forecast_q_sol_kw if forecast_q_sol_kw is not None else q_sol_kw

    t_curr = float(t_init_c)
    t_hist: list[float] = [round(t_curr, 2)]
    u_hist: list[float] = []
    tot_cost = 0.0
    max_viol = 0.0
    dt_h = float(kwargs.get("dt_h", 1.0))
    r_eff = float(kwargs.get("r_eff_c_per_kw", 1.5))
    c_eff = float(kwargs.get("c_eff_kwh_per_c", 45.0))
    s_fac = float(kwargs.get("solar_factor", 0.25))
    cop = float(kwargs.get("cop", 3.2))
    a = 1.0 - dt_h / (r_eff * c_eff)
    b = -(dt_h * cop) / c_eff

    for k in range(len(tariffs)):
        end = min(k + horizon, len(tariffs))
        o_win = [t_out_c[k]] + list(f_out[k + 1 : end])
        s_win = [q_sol_kw[k]] + list(f_sol[k + 1 : end])
        u_cmd, _ = solve_hvac_mpc_step(
            t_init_c=t_curr,
            t_out_forecast_c=o_win,
            q_sol_forecast_kw=s_win,
            q_int_forecast_kw=q_int_kw[k:end],
            tariff_dollar_kwh=tariffs[k:end],
            t_min_c=t_min_c[k:end],
            t_max_c=t_max_c[k:end],
            **kwargs,
        )
        w_act = (dt_h / c_eff) * (t_out_c[k] / r_eff + s_fac * q_sol_kw[k] + q_int_kw[k])
        t_next = float(a * t_curr + b * u_cmd + w_act)
        u_hist.append(round(u_cmd, 2))
        tot_cost += tariffs[k] * u_cmd * dt_h
        max_viol = max(max_viol, max(0.0, t_next - t_max_c[k], t_min_c[k] - t_next))
        t_curr = t_next
        t_hist.append(round(t_curr, 2))

    return HVACMPCResult(
        status="optimal",
        total_energy_cost_dollar=round(tot_cost, 2),
        total_cooling_kwh=round(sum(u_hist) * dt_h, 2),
        max_comfort_violation_c=round(max_viol, 3),
        zone_temp_c=t_hist,
        cooling_elec_kw=u_hist,
    )


def compare_hvac_mpc_vs_thermostat(
    t_init_c: float,
    t_out_c: list[float],
    q_sol_kw: list[float],
    q_int_kw: list[float],
    tariffs: list[float],
    t_min_c: list[float],
    t_max_c: list[float],
    forecast_t_out_c: list[float] | None = None,
    forecast_q_sol_kw: list[float] | None = None,
    horizon: int = 12,
    r_eff_c_per_kw: float = 1.35,
    c_eff_kwh_per_c: float = 42.0,
    solar_factor: float = 0.28,
    cop: float = 3.2,
    p_cool_max_kw: float = 25.0,
    comfort_penalty_dollar_per_c: float = 50.0,
    band_half_widths_c: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5),
    dt_h: float = 1.0,
) -> HVACComparisonResult:
    """Compare Perfect MPC, Noisy MPC, and reactive thermostat + comfort-band sweep."""
    kw = dict(
        r_eff_c_per_kw=r_eff_c_per_kw,
        c_eff_kwh_per_c=c_eff_kwh_per_c,
        solar_factor=solar_factor,
        cop=cop,
        p_cool_max_kw=p_cool_max_kw,
        comfort_penalty_dollar_per_c=comfort_penalty_dollar_per_c,
        dt_h=dt_h,
    )
    mpc_p = simulate_hvac_mpc(t_init_c, t_out_c, q_sol_kw, q_int_kw, tariffs, t_min_c, t_max_c, horizon=horizon, **kw)
    mpc_n = simulate_hvac_mpc(
        t_init_c, t_out_c, q_sol_kw, q_int_kw, tariffs, t_min_c, t_max_c,
        forecast_t_out_c=forecast_t_out_c, forecast_q_sol_kw=forecast_q_sol_kw,
        horizon=horizon, **kw,
    )

    # Reactive thermostat baseline: cools only to hold current t_max_c[k]
    a = 1.0 - dt_h / (r_eff_c_per_kw * c_eff_kwh_per_c)
    b = -(dt_h * cop) / c_eff_kwh_per_c
    t_curr = float(t_init_c)
    th_temp = [round(t_curr, 2)]
    th_cool: list[float] = []
    th_cost = 0.0
    for k in range(len(tariffs)):
        w_act = (dt_h / c_eff_kwh_per_c) * (t_out_c[k] / r_eff_c_per_kw + solar_factor * q_sol_kw[k] + q_int_kw[k])
        t_free = a * t_curr + w_act
        if t_free > t_max_c[k]:
            u_req = min(p_cool_max_kw, (t_max_c[k] - t_free) / b)
        else:
            u_req = 0.0
        t_curr = float(t_free + b * u_req)
        th_cool.append(round(u_req, 2))
        th_temp.append(round(t_curr, 2))
        th_cost += tariffs[k] * u_req * dt_h

    sav = th_cost - mpc_p.total_energy_cost_dollar
    sav_pct = (sav / th_cost * 100.0) if th_cost > 0 else 0.0

    sweep: list[ComfortBandPoint] = []
    for hw in band_half_widths_c:
        mid_min = [22.0 - hw if t_max_c[k] < 25.0 else t_min_c[k] for k in range(len(tariffs))]
        mid_max = [22.0 + hw if t_max_c[k] < 25.0 else t_max_c[k] for k in range(len(tariffs))]
        r = simulate_hvac_mpc(t_init_c, t_out_c, q_sol_kw, q_int_kw, tariffs, mid_min, mid_max, horizon=horizon, **kw)
        sweep.append(
            ComfortBandPoint(
                band_half_width_c=round(float(hw), 2),
                total_energy_cost_dollar=r.total_energy_cost_dollar,
                total_cooling_kwh=r.total_cooling_kwh,
                max_comfort_violation_c=r.max_comfort_violation_c,
            )
        )

    return HVACComparisonResult(
        mpc_perfect=mpc_p,
        mpc_noisy=mpc_n,
        thermostat_cost_dollar=round(th_cost, 2),
        thermostat_cooling_kwh=round(sum(th_cool) * dt_h, 2),
        thermostat_temp_c=th_temp,
        thermostat_cool_kw=th_cool,
        savings_vs_thermostat_dollar=round(sav, 2),
        savings_pct=round(sav_pct, 1),
        band_sweep=sweep,
    )
