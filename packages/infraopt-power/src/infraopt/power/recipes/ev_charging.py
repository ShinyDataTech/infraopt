"""Recipe 4.6: Transformer-constrained smart EV depot charging LP."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class EVChargingResult(BaseModel):
    status: str
    energy_cost_nzd: float
    demand_charge_nzd: float
    total_cost_nzd: float
    peak_total_kw: float
    transformer_limit_kw: float
    total_ev_load_kw: list[float]
    vehicle_schedules_kw: dict[str, list[float]]


def solve_smart_ev_charging(
    vehicles_df: pd.DataFrame,
    tariff_nzd_kwh: list[float],
    base_load_kw: list[float],
    transformer_limit_kw: float = 400.0,
    charge_efficiency: float = 0.92,
    demand_charge_nzd_kw_day: float = 0.50,
    dt_h: float = 1.0,
    solver_cfg: SolverConfig | None = None,
) -> EVChargingResult:
    """Schedule depot EV charging under arrival/departure windows and transformer limits."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    T = len(tariff_nzd_kwh)
    vehs = vehicles_df["vehicle_id"].astype(str).tolist()
    v_map = {str(r.vehicle_id): r for r in vehicles_df.itertuples(index=False)}

    model = pyo.ConcreteModel()
    model.V = pyo.Set(initialize=vehs)
    model.T = pyo.RangeSet(0, T - 1)

    def p_bounds(_, v, t):
        vr = v_map[v]
        if int(vr.arrival_slot) <= t < int(vr.departure_slot):
            return (0.0, float(vr.max_power_kw))
        return (0.0, 0.0)

    model.p = pyo.Var(model.V, model.T, bounds=p_bounds)
    model.p_peak = pyo.Var(domain=pyo.NonNegativeReals)

    model.obj = pyo.Objective(
        expr=sum(
            tariff_nzd_kwh[t] * (base_load_kw[t] + sum(model.p[v, t] for v in model.V)) * dt_h
            for t in model.T
        )
        + demand_charge_nzd_kw_day * model.p_peak,
        sense=pyo.minimize,
    )
    model.energy_req = pyo.Constraint(
        model.V,
        rule=lambda m, v: sum(charge_efficiency * m.p[v, t] * dt_h for t in m.T)
        >= float(v_map[v].energy_req_kwh),
    )
    model.tx_cap = pyo.Constraint(
        model.T,
        rule=lambda m, t: base_load_kw[t] + sum(m.p[v, t] for v in m.V) <= transformer_limit_kw,
    )
    model.peak_link = pyo.Constraint(
        model.T,
        rule=lambda m, t: m.p_peak >= base_load_kw[t] + sum(m.p[v, t] for v in m.V),
    )

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return EVChargingResult(
            status=meta.termination,
            energy_cost_nzd=0.0,
            demand_charge_nzd=0.0,
            total_cost_nzd=0.0,
            peak_total_kw=0.0,
            transformer_limit_kw=transformer_limit_kw,
            total_ev_load_kw=[],
            vehicle_schedules_kw={},
        )

    schedules = {v: [round(float(pyo.value(model.p[v, t])), 2) for t in model.T] for v in model.V}
    ev_load = [round(sum(schedules[v][t] for v in model.V), 2) for t in range(T)]
    peak_kw = float(pyo.value(model.p_peak))
    e_cost = sum(tariff_nzd_kwh[t] * (base_load_kw[t] + ev_load[t]) * dt_h for t in range(T))
    d_cost = demand_charge_nzd_kw_day * peak_kw

    return EVChargingResult(
        status=meta.termination,
        energy_cost_nzd=round(e_cost, 2),
        demand_charge_nzd=round(d_cost, 2),
        total_cost_nzd=round(e_cost + d_cost, 2),
        peak_total_kw=round(peak_kw, 2),
        transformer_limit_kw=transformer_limit_kw,
        total_ev_load_kw=ev_load,
        vehicle_schedules_kw=schedules,
    )
