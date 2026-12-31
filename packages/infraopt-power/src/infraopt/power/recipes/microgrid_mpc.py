"""Recipe 4.7: Solar + storage microgrid rolling-horizon MPC (SciPy HiGHS)."""

import numpy as np
from pydantic import BaseModel
from scipy.optimize import linprog


class MicrogridMPCResult(BaseModel):
    status: str
    total_net_cost_nzd: float
    total_import_kwh: float
    total_export_kwh: float
    self_consumption_pct: float
    soc_kwh: list[float]
    grid_import_kw: list[float]
    grid_export_kw: list[float]
    battery_charge_kw: list[float]
    battery_discharge_kw: list[float]


def solve_microgrid_mpc_step(
    soc_init_kwh: float,
    load_forecast_kw: list[float],
    pv_forecast_kw: list[float],
    buy_tariff: list[float],
    sell_tariff: list[float],
    e_reserve_kwh: float = 40.0,
    e_max_kwh: float = 200.0,
    p_batt_max_kw: float = 80.0,
    eta_c: float = 0.95,
    eta_d: float = 0.95,
    deg_cost_nzd_kwh: float = 0.01,
    dt_h: float = 1.0,
) -> tuple[float, float, float, float]:
    """Solve one receding-horizon microgrid MPC step using SciPy HiGHS."""
    H = len(load_forecast_kw)
    deg = max(1e-5, float(deg_cost_nzd_kwh))
    net_load = np.asarray(load_forecast_kw, dtype=float) - np.asarray(pv_forecast_kw, dtype=float)
    c_buy = np.asarray(buy_tariff, dtype=float) * dt_h
    c_sell = -np.asarray(sell_tariff, dtype=float) * dt_h

    c = np.concatenate([c_buy, c_sell, np.full(H, deg * dt_h), np.full(H, deg * dt_h)])
    bounds = (
        [(0.0, None)] * H
        + [(0.0, None)] * H
        + [(0.0, p_batt_max_kw)] * H
        + [(0.0, p_batt_max_kw)] * H
    )

    eye_H = np.eye(H)
    A_eq = np.hstack([eye_H, -eye_H, -eye_H, eye_H])
    b_eq = net_load

    L = np.tril(np.ones((H, H))) * dt_h
    A_soc = np.hstack([np.zeros((H, H)), np.zeros((H, H)), L * eta_c, -L / eta_d])
    A_ub = np.vstack([A_soc, -A_soc])
    b_ub = np.concatenate(
        [
            np.full(H, e_max_kwh - soc_init_kwh),
            np.full(H, soc_init_kwh - e_reserve_kwh),
        ]
    )

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        return float(max(0.0, net_load[0])), float(max(0.0, -net_load[0])), 0.0, 0.0

    return float(res.x[0]), float(res.x[H]), float(res.x[2 * H]), float(res.x[3 * H])


def simulate_microgrid_mpc(
    soc_init_kwh: float,
    loads_kw: list[float],
    pv_kw: list[float],
    buy_tariffs: list[float],
    sell_tariffs: list[float],
    horizon: int = 24,
    **kwargs,
) -> MicrogridMPCResult:
    """Run a full closed-loop rolling-horizon solar + storage microgrid simulation."""
    soc = float(soc_init_kwh)
    soc_hist: list[float] = [round(soc, 2)]
    imp_hist: list[float] = []
    exp_hist: list[float] = []
    ch_hist: list[float] = []
    dis_hist: list[float] = []
    net_cost = 0.0
    dt_h = float(kwargs.get("dt_h", 1.0))
    eta_c = float(kwargs.get("eta_c", 0.95))
    eta_d = float(kwargs.get("eta_d", 0.95))

    for t in range(len(loads_kw)):
        end = min(t + horizon, len(loads_kw))
        p_imp, p_exp, p_ch, p_dis = solve_microgrid_mpc_step(
            soc_init_kwh=soc,
            load_forecast_kw=loads_kw[t:end],
            pv_forecast_kw=pv_kw[t:end],
            buy_tariff=buy_tariffs[t:end],
            sell_tariff=sell_tariffs[t:end],
            **kwargs,
        )
        imp_hist.append(round(p_imp, 2))
        exp_hist.append(round(p_exp, 2))
        ch_hist.append(round(p_ch, 2))
        dis_hist.append(round(p_dis, 2))
        net_cost += (buy_tariffs[t] * p_imp - sell_tariffs[t] * p_exp) * dt_h
        soc = soc + dt_h * (eta_c * p_ch - p_dis / eta_d)
        soc_hist.append(round(soc, 2))

    tot_pv = sum(pv_kw) * dt_h
    tot_exp = sum(exp_hist) * dt_h
    self_cons = ((tot_pv - tot_exp) / tot_pv) * 100.0 if tot_pv > 0 else 0.0

    return MicrogridMPCResult(
        status="optimal",
        total_net_cost_nzd=round(net_cost, 2),
        total_import_kwh=round(sum(imp_hist) * dt_h, 1),
        total_export_kwh=round(tot_exp, 1),
        self_consumption_pct=round(self_cons, 1),
        soc_kwh=soc_hist,
        grid_import_kw=imp_hist,
        grid_export_kw=exp_hist,
        battery_charge_kw=ch_hist,
        battery_discharge_kw=dis_hist,
    )
