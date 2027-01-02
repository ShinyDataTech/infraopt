"""Recipes 4.6 & 4.6b: Smart EV depot charging LP vs. unmanaged charging & cap sweep."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class EVChargingResult(BaseModel):
    status: str
    energy_cost_dollar: float
    demand_charge_dollar: float
    total_cost_dollar: float
    peak_total_kw: float
    transformer_limit_kw: float
    total_ev_load_kw: list[float]
    vehicle_schedules_kw: dict[str, list[float]]


class EVTransformerSweepPoint(BaseModel):
    transformer_limit_kw: float
    status: str
    total_cost_dollar: float
    peak_total_kw: float


class EVComparisonResult(BaseModel):
    smart_result: EVChargingResult
    unmanaged_ev_load_kw: list[float]
    unmanaged_peak_kw: float
    unmanaged_cost_dollar: float
    unmanaged_overload_kw: float
    daily_savings_dollar: float
    savings_pct: float
    transformer_sweep: list[EVTransformerSweepPoint]


def solve_smart_ev_charging(
    vehicles_df: pd.DataFrame,
    tariff_dollar_kwh: list[float],
    base_load_kw: list[float],
    transformer_limit_kw: float = 400.0,
    charge_efficiency: float = 0.92,
    demand_charge_dollar_kw_day: float = 0.50,
    dt_h: float = 1.0,
    solver_cfg: SolverConfig | None = None,
) -> EVChargingResult:
    """Schedule depot EV charging under arrival/departure windows and transformer limits."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    T = len(tariff_dollar_kwh)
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
            tariff_dollar_kwh[t] * (base_load_kw[t] + sum(model.p[v, t] for v in model.V)) * dt_h
            for t in model.T
        )
        + demand_charge_dollar_kw_day * model.p_peak,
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
            energy_cost_dollar=0.0,
            demand_charge_dollar=0.0,
            total_cost_dollar=0.0,
            peak_total_kw=0.0,
            transformer_limit_kw=transformer_limit_kw,
            total_ev_load_kw=[],
            vehicle_schedules_kw={},
        )

    schedules = {v: [round(float(pyo.value(model.p[v, t])), 2) for t in model.T] for v in model.V}
    ev_load = [round(sum(schedules[v][t] for v in model.V), 2) for t in range(T)]
    peak_kw = float(pyo.value(model.p_peak))
    e_cost = sum(tariff_dollar_kwh[t] * (base_load_kw[t] + ev_load[t]) * dt_h for t in range(T))
    d_cost = demand_charge_dollar_kw_day * peak_kw

    return EVChargingResult(
        status=meta.termination,
        energy_cost_dollar=round(e_cost, 2),
        demand_charge_dollar=round(d_cost, 2),
        total_cost_dollar=round(e_cost + d_cost, 2),
        peak_total_kw=round(peak_kw, 2),
        transformer_limit_kw=transformer_limit_kw,
        total_ev_load_kw=ev_load,
        vehicle_schedules_kw=schedules,
    )


def compare_unmanaged_vs_smart_ev_charging(
    vehicles_df: pd.DataFrame,
    tariff_dollar_kwh: list[float],
    base_load_kw: list[float],
    transformer_limit_kw: float = 360.0,
    transformer_caps_kw: tuple[float, ...] = (300.0, 330.0, 360.0, 400.0, 460.0),
    charge_efficiency: float = 0.92,
    demand_charge_dollar_kw_day: float = 0.50,
    dt_h: float = 1.0,
    solver_cfg: SolverConfig | None = None,
) -> EVComparisonResult:
    """Compare immediate plug-and-charge EV load against smart LP and sweep transformer caps."""
    T = len(tariff_dollar_kwh)
    unm_load = [0.0] * T
    for r in vehicles_df.itertuples(index=False):
        rem_kwh = float(r.energy_req_kwh) / charge_efficiency
        pmax = float(r.max_power_kw)
        for t in range(int(r.arrival_slot), min(T, int(r.departure_slot))):
            if rem_kwh <= 1e-6:
                break
            draw = min(pmax, rem_kwh / dt_h)
            unm_load[t] += draw
            rem_kwh -= draw * dt_h

    unm_total = [base_load_kw[t] + unm_load[t] for t in range(T)]
    unm_peak = max(unm_total) if unm_total else 0.0
    unm_e_cost = sum(tariff_dollar_kwh[t] * unm_total[t] * dt_h for t in range(T))
    unm_cost = unm_e_cost + demand_charge_dollar_kw_day * unm_peak
    overload = max(0.0, unm_peak - transformer_limit_kw)

    smart = solve_smart_ev_charging(
        vehicles_df,
        tariff_dollar_kwh,
        base_load_kw,
        transformer_limit_kw=transformer_limit_kw,
        charge_efficiency=charge_efficiency,
        demand_charge_dollar_kw_day=demand_charge_dollar_kw_day,
        dt_h=dt_h,
        solver_cfg=solver_cfg,
    )
    savings = unm_cost - smart.total_cost_dollar if smart.status.lower() == "optimal" else 0.0
    sav_pct = (savings / unm_cost * 100.0) if unm_cost > 0 else 0.0

    sweep_pts: list[EVTransformerSweepPoint] = []
    for cap in transformer_caps_kw:
        rr = solve_smart_ev_charging(
            vehicles_df,
            tariff_dollar_kwh,
            base_load_kw,
            transformer_limit_kw=float(cap),
            charge_efficiency=charge_efficiency,
            demand_charge_dollar_kw_day=demand_charge_dollar_kw_day,
            dt_h=dt_h,
            solver_cfg=solver_cfg,
        )
        sweep_pts.append(
            EVTransformerSweepPoint(
                transformer_limit_kw=round(float(cap), 1),
                status=rr.status,
                total_cost_dollar=rr.total_cost_dollar,
                peak_total_kw=rr.peak_total_kw,
            )
        )

    return EVComparisonResult(
        smart_result=smart,
        unmanaged_ev_load_kw=[round(v, 2) for v in unm_load],
        unmanaged_peak_kw=round(unm_peak, 2),
        unmanaged_cost_dollar=round(unm_cost, 2),
        unmanaged_overload_kw=round(overload, 2),
        daily_savings_dollar=round(savings, 2),
        savings_pct=round(sav_pct, 1),
        transformer_sweep=sweep_pts,
    )
