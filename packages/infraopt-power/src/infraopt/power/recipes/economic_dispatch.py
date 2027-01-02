"""Recipes 4.2 & 4.2b: Economic Dispatch (LP), piecewise heat rates, and merit-order sweep."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class EconomicDispatchResult(BaseModel):
    status: str
    total_cost_dollar_h: float
    system_marginal_price_dollar_mwh: float | None
    total_dispatch_mw: float
    headroom_reserve_mw: float
    total_emissions_tco2_h: float
    marginal_unit: str | None
    dispatch_mw: dict[str, float]


class PiecewiseEDResult(BaseModel):
    status: str
    total_cost_dollar_h: float
    system_marginal_price_dollar_mwh: float | None
    total_dispatch_mw: float
    dispatch_by_gen_mw: dict[str, float]
    segment_dispatch_mw: dict[str, float]


class MeritOrderPoint(BaseModel):
    load_mw: float
    reserve_req_mw: float
    status: str
    total_cost_dollar_h: float
    smp_dollar_mwh: float | None
    emissions_tco2_h: float
    marginal_unit: str | None


def solve_economic_dispatch(
    generators_df: pd.DataFrame,
    total_load_mw: float,
    reserve_req_mw: float = 0.0,
    solver_cfg: SolverConfig | None = None,
) -> EconomicDispatchResult:
    """Solve single-node Economic Dispatch (LP) and extract the system marginal price."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    gens = generators_df["gen_id"].astype(str).tolist()
    g_map = {str(r.gen_id): r for r in generators_df.itertuples(index=False)}

    model = pyo.ConcreteModel()
    model.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    model.G = pyo.Set(initialize=gens)
    model.p = pyo.Var(
        model.G, bounds=lambda _, g: (float(g_map[g].p_min_mw), float(g_map[g].p_max_mw))
    )
    model.obj = pyo.Objective(
        expr=sum(float(g_map[g].var_cost_dollar_mwh) * model.p[g] for g in model.G),
        sense=pyo.minimize,
    )
    model.balance = pyo.Constraint(expr=sum(model.p[g] for g in model.G) == float(total_load_mw))
    if reserve_req_mw > 0.0:
        model.reserve = pyo.Constraint(
            expr=sum(float(g_map[g].p_max_mw) - model.p[g] for g in model.G) >= reserve_req_mw
        )

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return EconomicDispatchResult(
            status=meta.termination,
            total_cost_dollar_h=0.0,
            system_marginal_price_dollar_mwh=None,
            total_dispatch_mw=0.0,
            headroom_reserve_mw=0.0,
            total_emissions_tco2_h=0.0,
            marginal_unit=None,
            dispatch_mw={},
        )

    dispatch = {g: round(float(pyo.value(model.p[g])), 2) for g in model.G}
    tot_disp = sum(dispatch.values())
    headroom = sum(float(g_map[g].p_max_mw) - dispatch[g] for g in model.G)
    smp = float(model.dual[model.balance]) if model.balance in model.dual else None
    em_t = (
        sum(
            dispatch[g] * float(getattr(g_map[g], "emission_kg_mwh", 0.0))
            for g in model.G
        )
        / 1000.0
    )

    marg_unit = None
    for g in sorted(gens, key=lambda gid: float(g_map[gid].var_cost_dollar_mwh)):
        pmin = float(g_map[g].p_min_mw)
        pmax = float(g_map[g].p_max_mw)
        if pmin + 1e-2 < dispatch[g] < pmax - 1e-2:
            marg_unit = g
            break

    return EconomicDispatchResult(
        status=meta.termination,
        total_cost_dollar_h=round(float(pyo.value(model.obj)), 2),
        system_marginal_price_dollar_mwh=round(smp, 2) if smp is not None else None,
        total_dispatch_mw=round(tot_disp, 2),
        headroom_reserve_mw=round(headroom, 2),
        total_emissions_tco2_h=round(em_t, 2),
        marginal_unit=marg_unit,
        dispatch_mw=dispatch,
    )


def solve_piecewise_economic_dispatch(
    segments_df: pd.DataFrame,
    total_load_mw: float,
    reserve_req_mw: float = 0.0,
    solver_cfg: SolverConfig | None = None,
) -> PiecewiseEDResult:
    """Solve convex piecewise-linear Economic Dispatch across incremental heat-rate blocks."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    rows = list(segments_df.itertuples(index=False))
    seg_keys = [f"{r.gen_id}_S{int(r.seg_idx)}" for r in rows]
    s_map = {k: r for k, r in zip(seg_keys, rows, strict=True)}

    model = pyo.ConcreteModel()
    model.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    model.S = pyo.Set(initialize=seg_keys)
    model.ps = pyo.Var(model.S, bounds=lambda _, k: (0.0, float(s_map[k].seg_max_mw)))
    model.obj = pyo.Objective(
        expr=sum(float(s_map[k].seg_cost_dollar_mwh) * model.ps[k] for k in model.S),
        sense=pyo.minimize,
    )
    model.balance = pyo.Constraint(expr=sum(model.ps[k] for k in model.S) == float(total_load_mw))
    if reserve_req_mw > 0.0:
        model.reserve = pyo.Constraint(
            expr=sum(float(s_map[k].seg_max_mw) - model.ps[k] for k in model.S) >= reserve_req_mw
        )

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return PiecewiseEDResult(
            status=meta.termination,
            total_cost_dollar_h=0.0,
            system_marginal_price_dollar_mwh=None,
            total_dispatch_mw=0.0,
            dispatch_by_gen_mw={},
            segment_dispatch_mw={},
        )

    seg_disp = {k: round(float(pyo.value(model.ps[k])), 2) for k in model.S}
    by_gen: dict[str, float] = {}
    for k, val in seg_disp.items():
        gid = str(s_map[k].gen_id)
        by_gen[gid] = round(by_gen.get(gid, 0.0) + val, 2)

    smp = float(model.dual[model.balance]) if model.balance in model.dual else None
    return PiecewiseEDResult(
        status=meta.termination,
        total_cost_dollar_h=round(float(pyo.value(model.obj)), 2),
        system_marginal_price_dollar_mwh=round(smp, 2) if smp is not None else None,
        total_dispatch_mw=round(sum(seg_disp.values()), 2),
        dispatch_by_gen_mw=by_gen,
        segment_dispatch_mw=seg_disp,
    )


def sweep_merit_order_curve(
    generators_df: pd.DataFrame,
    load_levels_mw: tuple[float, ...] | list[float],
    reserve_req_mw: float = 0.0,
    solver_cfg: SolverConfig | None = None,
) -> list[MeritOrderPoint]:
    """Sweep Economic Dispatch across load levels to map the SMP step curve and emissions."""
    points: list[MeritOrderPoint] = []
    for load in load_levels_mw:
        res = solve_economic_dispatch(
            generators_df, float(load), reserve_req_mw=reserve_req_mw, solver_cfg=solver_cfg
        )
        points.append(
            MeritOrderPoint(
                load_mw=round(float(load), 1),
                reserve_req_mw=round(float(reserve_req_mw), 1),
                status=res.status,
                total_cost_dollar_h=res.total_cost_dollar_h,
                smp_dollar_mwh=res.system_marginal_price_dollar_mwh,
                emissions_tco2_h=res.total_emissions_tco2_h,
                marginal_unit=res.marginal_unit,
            )
        )
    return points
