"""Recipe 4.4: 24-hour thermal & hydro Unit Commitment MILP."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class UnitCommitmentResult(BaseModel):
    status: str
    total_cost_nzd: float
    total_startup_cost_nzd: float
    total_fuel_cost_nzd: float
    total_startups: int
    commitment_matrix: dict[str, list[int]]
    dispatch_mw: dict[str, list[float]]


def solve_unit_commitment(
    generators_df: pd.DataFrame,
    load_profile_mw: list[float],
    reserve_req_mw: float = 0.0,
    solver_cfg: SolverConfig | None = None,
) -> UnitCommitmentResult:
    """Solve 24-hour Unit Commitment (MILP) with startup costs, ramping, and reserves."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=30.0, mip_rel_gap=0.01)
    T = len(load_profile_mw)
    gens = generators_df["gen_id"].astype(str).tolist()
    g_map = {str(r.gen_id): r for r in generators_df.itertuples(index=False)}

    model = pyo.ConcreteModel()
    model.G = pyo.Set(initialize=gens)
    model.T = pyo.RangeSet(0, T - 1)
    model.u = pyo.Var(model.G, model.T, domain=pyo.Binary)
    model.y = pyo.Var(model.G, model.T, domain=pyo.Binary)
    model.p = pyo.Var(model.G, model.T, domain=pyo.NonNegativeReals)

    model.obj = pyo.Objective(
        expr=sum(
            float(g_map[g].var_cost_nzd_mwh) * model.p[g, t]
            + float(g_map[g].no_load_cost_nzd_h) * model.u[g, t]
            + float(g_map[g].startup_cost_nzd) * model.y[g, t]
            for g in model.G
            for t in model.T
        ),
        sense=pyo.minimize,
    )
    model.balance = pyo.Constraint(
        model.T, rule=lambda m, t: sum(m.p[g, t] for g in m.G) == load_profile_mw[t]
    )
    model.p_min = pyo.Constraint(
        model.G, model.T, rule=lambda m, g, t: m.p[g, t] >= float(g_map[g].p_min_mw) * m.u[g, t]
    )
    model.p_max = pyo.Constraint(
        model.G, model.T, rule=lambda m, g, t: m.p[g, t] <= float(g_map[g].p_max_mw) * m.u[g, t]
    )
    if reserve_req_mw > 0.0:
        model.reserve = pyo.Constraint(
            model.T,
            rule=lambda m, t: sum(
                float(g_map[g].p_max_mw) * m.u[g, t] - m.p[g, t] for g in m.G
            )
            >= reserve_req_mw,
        )
    model.startup = pyo.Constraint(
        model.G,
        model.T,
        rule=lambda m, g, t: m.y[g, t] >= m.u[g, t] - (0 if t == 0 else m.u[g, t - 1]),
    )
    model.ramp_up = pyo.Constraint(
        model.G,
        model.T,
        rule=lambda m, g, t: pyo.Constraint.Skip
        if t == 0
        else m.p[g, t] - m.p[g, t - 1] <= float(g_map[g].ramp_mw_h),
    )
    model.ramp_dn = pyo.Constraint(
        model.G,
        model.T,
        rule=lambda m, g, t: pyo.Constraint.Skip
        if t == 0
        else m.p[g, t - 1] - m.p[g, t] <= float(g_map[g].ramp_mw_h),
    )

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return UnitCommitmentResult(
            status=meta.termination,
            total_cost_nzd=0.0,
            total_startup_cost_nzd=0.0,
            total_fuel_cost_nzd=0.0,
            total_startups=0,
            commitment_matrix={},
            dispatch_mw={},
        )

    comm = {g: [int(round(float(pyo.value(model.u[g, t])))) for t in model.T] for g in model.G}
    disp = {g: [round(float(pyo.value(model.p[g, t])), 2) for t in model.T] for g in model.G}
    startup_cost = sum(
        float(g_map[g].startup_cost_nzd) * int(round(float(pyo.value(model.y[g, t]))))
        for g in model.G
        for t in model.T
    )
    fuel_cost = sum(
        float(g_map[g].var_cost_nzd_mwh) * disp[g][t]
        + float(g_map[g].no_load_cost_nzd_h) * comm[g][t]
        for g in model.G
        for t in model.T
    )
    total_starts = sum(
        int(round(float(pyo.value(model.y[g, t])))) for g in model.G for t in model.T
    )

    return UnitCommitmentResult(
        status=meta.termination,
        total_cost_nzd=round(startup_cost + fuel_cost, 2),
        total_startup_cost_nzd=round(startup_cost, 2),
        total_fuel_cost_nzd=round(fuel_cost, 2),
        total_startups=total_starts,
        commitment_matrix=comm,
        dispatch_mw=disp,
    )
