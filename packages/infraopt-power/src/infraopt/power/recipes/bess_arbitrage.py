"""Recipe 4.5: BESS arbitrage, degradation cost, and peak-demand shaving LP."""

import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class BESSDispatchResult(BaseModel):
    status: str
    energy_cost_nzd: float
    demand_charge_nzd: float
    degradation_cost_nzd: float
    total_cost_nzd: float
    peak_import_mw: float
    charge_mw: list[float]
    discharge_mw: list[float]
    soc_mwh: list[float]


def solve_bess_arbitrage(
    price_nzd_mwh: list[float],
    site_load_mw: list[float],
    e_min_mwh: float = 2.0,
    e_max_mwh: float = 20.0,
    e_init_mwh: float = 10.0,
    p_max_mw: float = 5.0,
    eta_c: float = 0.95,
    eta_d: float = 0.95,
    deg_cost_nzd_mwh: float = 8.0,
    demand_charge_nzd_mw_day: float = 250.0,
    dt_h: float = 1.0,
    solver_cfg: SolverConfig | None = None,
) -> BESSDispatchResult:
    """Co-optimize BESS arbitrage, throughput degradation, and peak-demand shaving."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    T = len(price_nzd_mwh)
    deg = max(1e-3, float(deg_cost_nzd_mwh))

    model = pyo.ConcreteModel()
    model.T = pyo.RangeSet(0, T - 1)
    model.T_soc = pyo.RangeSet(0, T)
    model.p_ch = pyo.Var(model.T, bounds=(0.0, p_max_mw))
    model.p_dis = pyo.Var(model.T, bounds=(0.0, p_max_mw))
    model.soc = pyo.Var(model.T_soc, bounds=(e_min_mwh, e_max_mwh))
    model.p_peak = pyo.Var(domain=pyo.NonNegativeReals)

    model.obj = pyo.Objective(
        expr=sum(
            (
                price_nzd_mwh[t] * (site_load_mw[t] + model.p_ch[t] - model.p_dis[t])
                + deg * (model.p_ch[t] + model.p_dis[t])
            )
            * dt_h
            for t in model.T
        )
        + demand_charge_nzd_mw_day * model.p_peak,
        sense=pyo.minimize,
    )
    model.soc_init = pyo.Constraint(expr=model.soc[0] == e_init_mwh)
    model.soc_end = pyo.Constraint(expr=model.soc[T] >= e_init_mwh)
    model.soc_dyn = pyo.Constraint(
        model.T,
        rule=lambda m, t: m.soc[t + 1] == m.soc[t] + dt_h * (eta_c * m.p_ch[t] - m.p_dis[t] / eta_d),
    )
    model.peak_link = pyo.Constraint(
        model.T, rule=lambda m, t: m.p_peak >= site_load_mw[t] + m.p_ch[t] - m.p_dis[t]
    )

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return BESSDispatchResult(
            status=meta.termination,
            energy_cost_nzd=0.0,
            demand_charge_nzd=0.0,
            degradation_cost_nzd=0.0,
            total_cost_nzd=0.0,
            peak_import_mw=0.0,
            charge_mw=[],
            discharge_mw=[],
            soc_mwh=[],
        )

    ch = [round(float(pyo.value(model.p_ch[t])), 3) for t in model.T]
    dis = [round(float(pyo.value(model.p_dis[t])), 3) for t in model.T]
    soc = [round(float(pyo.value(model.soc[t])), 3) for t in model.T_soc]
    peak_mw = float(pyo.value(model.p_peak))
    e_cost = sum(price_nzd_mwh[t] * (site_load_mw[t] + ch[t] - dis[t]) * dt_h for t in range(T))
    d_cost = demand_charge_nzd_mw_day * peak_mw
    w_cost = sum(deg * (ch[t] + dis[t]) * dt_h for t in range(T))

    return BESSDispatchResult(
        status=meta.termination,
        energy_cost_nzd=round(e_cost, 2),
        demand_charge_nzd=round(d_cost, 2),
        degradation_cost_nzd=round(w_cost, 2),
        total_cost_nzd=round(e_cost + d_cost + w_cost, 2),
        peak_import_mw=round(peak_mw, 3),
        charge_mw=ch,
        discharge_mw=dis,
        soc_mwh=soc,
    )
