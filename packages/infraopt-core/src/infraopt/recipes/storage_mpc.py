"""Recipe 9.1: Rolling-horizon battery/storage MPC using SciPy HiGHS."""

import numpy as np
from pydantic import BaseModel
from scipy.optimize import linprog


class MPCResult(BaseModel):
    status: str
    total_cost_dollar: float
    soc_trajectory_kwh: list[float]
    charge_kw: list[float]
    discharge_kw: list[float]


def solve_storage_mpc_step(
    soc_init_kwh: float,
    price_forecast: list[float],
    load_forecast_kw: list[float],
    e_min_kwh: float = 20.0,
    e_max_kwh: float = 200.0,
    p_max_kw: float = 50.0,
    eta_c: float = 0.95,
    eta_d: float = 0.95,
    dt_h: float = 1.0,
    deg_cost_dollar_kwh: float = 0.01,
) -> tuple[float, float, list[float]]:
    """Solve one receding-horizon storage MPC window using HiGHS LP."""
    H = len(price_forecast)
    prices = np.asarray(price_forecast, dtype=float)
    deg = max(1e-5, float(deg_cost_dollar_kwh))

    c_ch = (prices + deg) * dt_h
    c_dis = (-prices + deg) * dt_h
    c = np.concatenate([c_ch, c_dis])
    bounds = [(0.0, p_max_kw)] * (2 * H)

    L = np.tril(np.ones((H, H)))
    A_soc = np.hstack([L * (eta_c * dt_h), -L * (dt_h / eta_d)])

    A_ub = np.vstack([A_soc, -A_soc])
    b_ub = np.concatenate(
        [
            np.full(H, e_max_kwh - soc_init_kwh),
            np.full(H, soc_init_kwh - e_min_kwh),
        ]
    )

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return 0.0, 0.0, [float(soc_init_kwh)] * H

    p_ch = res.x[:H]
    p_dis = res.x[H:]
    soc_traj = soc_init_kwh + A_soc @ res.x
    return float(p_ch[0]), float(p_dis[0]), soc_traj.tolist()


def simulate_storage_mpc(
    soc_init_kwh: float,
    prices: list[float],
    loads_kw: list[float],
    horizon: int = 24,
    **kwargs,
) -> MPCResult:
    """Run a full rolling-horizon MPC simulation over the price and load series."""
    soc = float(soc_init_kwh)
    soc_hist: list[float] = [round(soc, 2)]
    ch_hist: list[float] = []
    dis_hist: list[float] = []
    total_cost = 0.0
    dt_h = float(kwargs.get("dt_h", 1.0))
    eta_c = float(kwargs.get("eta_c", 0.95))
    eta_d = float(kwargs.get("eta_d", 0.95))

    for t in range(len(prices)):
        end = min(t + horizon, len(prices))
        p_ch, p_dis, _ = solve_storage_mpc_step(
            soc_init_kwh=soc,
            price_forecast=prices[t:end],
            load_forecast_kw=loads_kw[t:end],
            **kwargs,
        )
        ch_hist.append(round(p_ch, 2))
        dis_hist.append(round(p_dis, 2))
        total_cost += prices[t] * (loads_kw[t] + p_ch - p_dis) * dt_h
        soc = soc + dt_h * (eta_c * p_ch - p_dis / eta_d)
        soc_hist.append(round(soc, 2))

    return MPCResult(
        status="optimal",
        total_cost_dollar=round(total_cost, 2),
        soc_trajectory_kwh=soc_hist,
        charge_kw=ch_hist,
        discharge_kw=dis_hist,
    )
