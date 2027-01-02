"""Recipe 3.5: Variable-speed pump dispatch and peak-demand charge shaving MILP."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class VSDDispatchResult(BaseModel):
    status: str
    energy_cost_dollar: float
    demand_charge_dollar: float
    total_cost_dollar: float
    peak_power_kw: float
    hourly_flow_m3h: list[float]
    hourly_power_kw: list[float]
    tank_volume_m3: list[float]


class DemandChargeSweepPoint(BaseModel):
    demand_charge_dollar_kw_day: float
    status: str
    peak_power_kw: float
    energy_cost_dollar: float
    demand_charge_dollar: float
    total_cost_dollar: float
    total_kwh: float


def solve_vsd_peak_shaving(
    curve_df: pd.DataFrame,
    tariff_dollar_kwh: list[float],
    demand_m3h: list[float],
    v_init_m3: float,
    v_min_m3: float,
    v_max_m3: float,
    demand_charge_dollar_kw_day: float = 0.65,
    solver_cfg: SolverConfig | None = None,
) -> VSDDispatchResult:
    """Co-optimize VSD pump flow, ToU energy charges, and peak-demand charges."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    bp = curve_df.sort_values("flow_m3h").reset_index(drop=True)
    Q = bp["flow_m3h"].astype(float).tolist()
    P = bp["power_kw"].astype(float).tolist()
    K = len(Q) - 1
    T = len(tariff_dollar_kwh)

    model = pyo.ConcreteModel()
    model.T = pyo.RangeSet(0, T - 1)
    model.T_vol = pyo.RangeSet(0, T)
    model.S = pyo.RangeSet(0, K - 1)

    model.z = pyo.Var(model.T, model.S, domain=pyo.Binary)
    model.alpha = pyo.Var(model.T, model.S, domain=pyo.UnitInterval)
    model.q = pyo.Var(model.T, domain=pyo.NonNegativeReals)
    model.p = pyo.Var(model.T, domain=pyo.NonNegativeReals)
    model.p_peak = pyo.Var(domain=pyo.NonNegativeReals)
    model.V = pyo.Var(model.T_vol, bounds=(v_min_m3, v_max_m3))

    model.obj = pyo.Objective(
        expr=sum(tariff_dollar_kwh[t] * model.p[t] for t in model.T)
        + demand_charge_dollar_kw_day * model.p_peak,
        sense=pyo.minimize,
    )
    model.v_init = pyo.Constraint(expr=model.V[0] == v_init_m3)
    model.v_end = pyo.Constraint(expr=model.V[T] >= v_init_m3)
    model.balance = pyo.Constraint(
        model.T, rule=lambda m, t: m.V[t + 1] == m.V[t] + m.q[t] - demand_m3h[t]
    )
    model.peak_link = pyo.Constraint(model.T, rule=lambda m, t: m.p_peak >= m.p[t])
    model.one_seg = pyo.Constraint(model.T, rule=lambda m, t: sum(m.z[t, k] for k in m.S) == 1)
    model.alpha_link = pyo.Constraint(
        model.T, model.S, rule=lambda m, t, k: m.alpha[t, k] <= m.z[t, k]
    )
    model.q_interp = pyo.Constraint(
        model.T,
        rule=lambda m, t: m.q[t]
        == sum(Q[k] * m.z[t, k] + (Q[k + 1] - Q[k]) * m.alpha[t, k] for k in m.S),
    )
    model.p_interp = pyo.Constraint(
        model.T,
        rule=lambda m, t: m.p[t]
        == sum(P[k] * m.z[t, k] + (P[k + 1] - P[k]) * m.alpha[t, k] for k in m.S),
    )

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return VSDDispatchResult(
            status=meta.termination,
            energy_cost_dollar=0.0,
            demand_charge_dollar=0.0,
            total_cost_dollar=0.0,
            peak_power_kw=0.0,
            hourly_flow_m3h=[],
            hourly_power_kw=[],
            tank_volume_m3=[],
        )

    flows = [round(float(pyo.value(model.q[t])), 2) for t in model.T]
    powers = [round(float(pyo.value(model.p[t])), 2) for t in model.T]
    vols = [round(float(pyo.value(model.V[t])), 1) for t in model.T_vol]
    peak_kw = float(pyo.value(model.p_peak))
    e_cost = sum(tariff_dollar_kwh[t] * powers[t] for t in range(T))
    d_cost = demand_charge_dollar_kw_day * peak_kw

    return VSDDispatchResult(
        status=meta.termination,
        energy_cost_dollar=round(e_cost, 2),
        demand_charge_dollar=round(d_cost, 2),
        total_cost_dollar=round(e_cost + d_cost, 2),
        peak_power_kw=round(peak_kw, 2),
        hourly_flow_m3h=flows,
        hourly_power_kw=powers,
        tank_volume_m3=vols,
    )


def sweep_vsd_demand_charge(
    curve_df: pd.DataFrame,
    tariff_dollar_kwh: list[float],
    demand_m3h: list[float],
    v_init_m3: float,
    v_min_m3: float,
    v_max_m3: float,
    demand_charges_dollar_kw_day: tuple[float, ...] = (0.0, 0.35, 0.65, 1.0, 1.5),
    solver_cfg: SolverConfig | None = None,
) -> list[DemandChargeSweepPoint]:
    """Trace peak kW shaving and energy/ratchet trade-off as demand charges increase."""
    out: list[DemandChargeSweepPoint] = []
    for dc in demand_charges_dollar_kw_day:
        r = solve_vsd_peak_shaving(
            curve_df,
            tariff_dollar_kwh,
            demand_m3h,
            v_init_m3,
            v_min_m3,
            v_max_m3,
            demand_charge_dollar_kw_day=float(dc),
            solver_cfg=solver_cfg,
        )
        out.append(
            DemandChargeSweepPoint(
                demand_charge_dollar_kw_day=float(dc),
                status=r.status,
                peak_power_kw=r.peak_power_kw,
                energy_cost_dollar=r.energy_cost_dollar,
                demand_charge_dollar=r.demand_charge_dollar,
                total_cost_dollar=r.total_cost_dollar,
                total_kwh=round(sum(r.hourly_power_kw), 1),
            )
        )
    return out
