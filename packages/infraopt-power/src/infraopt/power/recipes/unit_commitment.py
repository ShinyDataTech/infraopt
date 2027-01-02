"""Recipes 4.4 & 4.4b: Unit Commitment MILP with min up/down times, hydro energy & uplift."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class UnitCommitmentResult(BaseModel):
    status: str
    total_cost_dollar: float
    total_startup_cost_dollar: float
    total_fuel_cost_dollar: float
    total_no_load_cost_dollar: float
    total_startups: int
    commitment_matrix: dict[str, list[int]]
    dispatch_mw: dict[str, list[float]]


class UCReservePoint(BaseModel):
    reserve_req_mw: float
    status: str
    total_cost_dollar: float
    total_startups: int


class UCComparisonResult(BaseModel):
    milp_full: UnitCommitmentResult
    lp_relaxation_cost_dollar: float
    integrality_gap_dollar: float
    integrality_gap_pct: float
    no_min_up_down_cost_dollar: float
    hydro_daily_mwh: dict[str, float]
    reserve_sweep: list[UCReservePoint]


def solve_unit_commitment(
    generators_df: pd.DataFrame,
    load_profile_mw: list[float],
    reserve_req_mw: float = 0.0,
    enforce_min_up_down: bool = False,
    enforce_hydro_energy: bool = False,
    relax_binary: bool = False,
    solver_cfg: SolverConfig | None = None,
) -> UnitCommitmentResult:
    """Solve Unit Commitment (MILP or LP relaxation) with startups, ramping, and reserves."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=30.0, mip_rel_gap=0.01)
    T = len(load_profile_mw)
    gens = generators_df["gen_id"].astype(str).tolist()
    g_map = {str(r.gen_id): r for r in generators_df.itertuples(index=False)}

    model = pyo.ConcreteModel()
    model.G = pyo.Set(initialize=gens)
    model.T = pyo.RangeSet(0, T - 1)
    if relax_binary:
        model.u = pyo.Var(model.G, model.T, bounds=(0.0, 1.0))
        model.y = pyo.Var(model.G, model.T, bounds=(0.0, 1.0))
        model.z = pyo.Var(model.G, model.T, bounds=(0.0, 1.0))
    else:
        model.u = pyo.Var(model.G, model.T, domain=pyo.Binary)
        model.y = pyo.Var(model.G, model.T, domain=pyo.Binary)
        model.z = pyo.Var(model.G, model.T, domain=pyo.Binary)
    model.p = pyo.Var(model.G, model.T, domain=pyo.NonNegativeReals)

    model.obj = pyo.Objective(
        expr=sum(
            float(g_map[g].var_cost_dollar_mwh) * model.p[g, t]
            + float(g_map[g].no_load_cost_dollar_h) * model.u[g, t]
            + float(g_map[g].startup_cost_dollar) * model.y[g, t]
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
    model.logic = pyo.Constraint(
        model.G,
        model.T,
        rule=lambda m, g, t: m.y[g, t] - m.z[g, t]
        == m.u[g, t] - (0 if t == 0 else m.u[g, t - 1]),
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

    if enforce_min_up_down:
        model.min_up = pyo.ConstraintList()
        model.min_dn = pyo.ConstraintList()
        for g in model.G:
            ut = int(getattr(g_map[g], "min_up_h", 1))
            dt = int(getattr(g_map[g], "min_down_h", 1))
            if ut > 1:
                for t in range(T):
                    end = min(T, t + ut)
                    model.min_up.add(
                        sum(model.u[g, tau] for tau in range(t, end)) >= (end - t) * model.y[g, t]
                    )
            if dt > 1:
                for t in range(T):
                    end = min(T, t + dt)
                    model.min_dn.add(
                        sum(1 - model.u[g, tau] for tau in range(t, end))
                        >= (end - t) * model.z[g, t]
                    )

    if enforce_hydro_energy:
        model.energy_cap = pyo.ConstraintList()
        for g in model.G:
            e_max = getattr(g_map[g], "max_daily_mwh", None)
            if e_max is not None and float(e_max) > 0:
                model.energy_cap.add(sum(model.p[g, t] for t in model.T) <= float(e_max))

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return UnitCommitmentResult(
            status=meta.termination,
            total_cost_dollar=0.0,
            total_startup_cost_dollar=0.0,
            total_fuel_cost_dollar=0.0,
            total_no_load_cost_dollar=0.0,
            total_startups=0,
            commitment_matrix={},
            dispatch_mw={},
        )

    comm = {g: [int(round(float(pyo.value(model.u[g, t])))) for t in model.T] for g in model.G}
    disp = {g: [round(float(pyo.value(model.p[g, t])), 2) for t in model.T] for g in model.G}
    startup_cost = sum(
        float(g_map[g].startup_cost_dollar) * float(pyo.value(model.y[g, t]))
        for g in model.G
        for t in model.T
    )
    no_load_cost = sum(
        float(g_map[g].no_load_cost_dollar_h) * float(pyo.value(model.u[g, t]))
        for g in model.G
        for t in model.T
    )
    fuel_cost = sum(
        float(g_map[g].var_cost_dollar_mwh) * float(pyo.value(model.p[g, t]))
        for g in model.G
        for t in model.T
    )
    total_starts = sum(
        int(round(float(pyo.value(model.y[g, t])))) for g in model.G for t in model.T
    )

    return UnitCommitmentResult(
        status=meta.termination,
        total_cost_dollar=round(startup_cost + no_load_cost + fuel_cost, 2),
        total_startup_cost_dollar=round(startup_cost, 2),
        total_fuel_cost_dollar=round(fuel_cost, 2),
        total_no_load_cost_dollar=round(no_load_cost, 2),
        total_startups=total_starts,
        commitment_matrix=comm,
        dispatch_mw=disp,
    )


def compare_uc_relaxation_and_reserves(
    generators_df: pd.DataFrame,
    load_profile_mw: list[float],
    reserve_req_mw: float = 35.0,
    reserve_sweep_mw: tuple[float, ...] = (0.0, 20.0, 35.0, 50.0, 65.0),
    solver_cfg: SolverConfig | None = None,
) -> UCComparisonResult:
    """Compare full UC MILP vs. LP relaxation, min up/down removal, and spinning-reserve sweep."""
    milp_full = solve_unit_commitment(
        generators_df,
        load_profile_mw,
        reserve_req_mw=reserve_req_mw,
        enforce_min_up_down=True,
        enforce_hydro_energy=True,
        solver_cfg=solver_cfg,
    )
    lp_rel = solve_unit_commitment(
        generators_df,
        load_profile_mw,
        reserve_req_mw=reserve_req_mw,
        enforce_min_up_down=True,
        enforce_hydro_energy=True,
        relax_binary=True,
        solver_cfg=solver_cfg,
    )
    no_mud = solve_unit_commitment(
        generators_df,
        load_profile_mw,
        reserve_req_mw=reserve_req_mw,
        enforce_min_up_down=False,
        enforce_hydro_energy=True,
        solver_cfg=solver_cfg,
    )

    gap_d = max(0.0, milp_full.total_cost_dollar - lp_rel.total_cost_dollar)
    gap_pct = (gap_d / milp_full.total_cost_dollar * 100.0) if milp_full.total_cost_dollar > 0 else 0.0

    hydro_mwh = {
        str(r.gen_id): round(sum(milp_full.dispatch_mw.get(str(r.gen_id), [])), 1)
        for r in generators_df.itertuples(index=False)
        if "hydro" in str(getattr(r, "fuel_type", "")).lower() or "HYDRO" in str(r.gen_id).upper()
    }

    sweep_pts: list[UCReservePoint] = []
    for req in reserve_sweep_mw:
        rr = solve_unit_commitment(
            generators_df,
            load_profile_mw,
            reserve_req_mw=float(req),
            enforce_min_up_down=True,
            enforce_hydro_energy=True,
            solver_cfg=solver_cfg,
        )
        sweep_pts.append(
            UCReservePoint(
                reserve_req_mw=round(float(req), 1),
                status=rr.status,
                total_cost_dollar=rr.total_cost_dollar,
                total_startups=rr.total_startups,
            )
        )

    return UCComparisonResult(
        milp_full=milp_full,
        lp_relaxation_cost_dollar=lp_rel.total_cost_dollar,
        integrality_gap_dollar=round(gap_d, 2),
        integrality_gap_pct=round(gap_pct, 2),
        no_min_up_down_cost_dollar=no_mud.total_cost_dollar,
        hydro_daily_mwh=hydro_mwh,
        reserve_sweep=sweep_pts,
    )
