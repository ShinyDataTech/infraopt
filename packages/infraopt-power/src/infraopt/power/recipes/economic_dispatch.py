"""Recipe 4.2: Single-node Economic Dispatch (LP) with spinning reserve and dual SMP."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class EconomicDispatchResult(BaseModel):
    status: str
    total_cost_nzd_h: float
    system_marginal_price_nzd_mwh: float | None
    total_dispatch_mw: float
    headroom_reserve_mw: float
    dispatch_mw: dict[str, float]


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
        expr=sum(float(g_map[g].var_cost_nzd_mwh) * model.p[g] for g in model.G),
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
            total_cost_nzd_h=0.0,
            system_marginal_price_nzd_mwh=None,
            total_dispatch_mw=0.0,
            headroom_reserve_mw=0.0,
            dispatch_mw={},
        )

    dispatch = {g: round(float(pyo.value(model.p[g])), 2) for g in model.G}
    tot_disp = sum(dispatch.values())
    headroom = sum(float(g_map[g].p_max_mw) - dispatch[g] for g in model.G)
    smp = float(model.dual[model.balance]) if model.balance in model.dual else None

    return EconomicDispatchResult(
        status=meta.termination,
        total_cost_nzd_h=round(float(pyo.value(model.obj)), 2),
        system_marginal_price_nzd_mwh=round(smp, 2) if smp is not None else None,
        total_dispatch_mw=round(tot_disp, 2),
        headroom_reserve_mw=round(headroom, 2),
        dispatch_mw=dispatch,
    )
