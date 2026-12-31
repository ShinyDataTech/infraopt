"""Recipe 6.5: Multi-utility 'Dig-Once' integrated corridor bundling MILP."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class BundledProjectItem(BaseModel):
    corridor_id: str
    year: int
    project_id: str
    sector: str
    direct_cost_nzd: float


class DigOnceResult(BaseModel):
    status: str
    total_direct_cost_nzd: float
    total_setup_cost_nzd: float
    standalone_setup_cost_nzd: float
    mobilization_savings_nzd: float
    corridor_openings: int
    schedule: list[BundledProjectItem]


def solve_dig_once_bundling(
    projects_df: pd.DataFrame,
    corridor_setup_cost_nzd: dict[str, float],
    annual_budget_nzd: float,
    horizon_years: int = 5,
    solver_cfg: SolverConfig | None = None,
) -> DigOnceResult:
    """Coordinate multi-utility renewals on shared corridors to minimize total CapEx + setups + risk."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=30.0, mip_rel_gap=0.01)

    p_ids = projects_df["project_id"].astype(str).tolist()
    p_map = {str(r.project_id): r for r in projects_df.itertuples(index=False)}
    corridors = sorted(projects_df["corridor_id"].astype(str).unique().tolist())

    model = pyo.ConcreteModel()
    model.I = pyo.Set(initialize=p_ids)
    model.C = pyo.Set(initialize=corridors)
    model.T = pyo.RangeSet(1, horizon_years)
    model.x = pyo.Var(model.I, model.T, domain=pyo.Binary)
    model.z = pyo.Var(model.C, model.T, domain=pyo.Binary)

    direct_expr = sum(
        float(p_map[i].direct_cost_nzd) * model.x[i, t] for i in model.I for t in model.T
    )
    setup_expr = sum(
        float(corridor_setup_cost_nzd.get(c, 50_000.0)) * model.z[c, t]
        for c in model.C
        for t in model.T
    )
    risk_expr = sum(
        float(p_map[i].annual_risk_cost_nzd)
        * (1.0 - sum(model.x[i, tau] for tau in range(1, t + 1)))
        for i in model.I
        for t in model.T
    )
    model.obj = pyo.Objective(expr=direct_expr + setup_expr + risk_expr, sense=pyo.minimize)
    model.once = pyo.Constraint(model.I, rule=lambda m, i: sum(m.x[i, t] for t in m.T) <= 1)
    model.bundle_link = pyo.Constraint(
        model.I, model.T, rule=lambda m, i, t: m.x[i, t] <= m.z[str(p_map[i].corridor_id), t]
    )
    model.budget = pyo.Constraint(
        model.T,
        rule=lambda m, t: sum(float(p_map[i].direct_cost_nzd) * m.x[i, t] for i in m.I)
        + sum(float(corridor_setup_cost_nzd.get(c, 50_000.0)) * m.z[c, t] for c in m.C)
        <= annual_budget_nzd,
    )

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return DigOnceResult(
            status=meta.termination,
            total_direct_cost_nzd=0.0,
            total_setup_cost_nzd=0.0,
            standalone_setup_cost_nzd=0.0,
            mobilization_savings_nzd=0.0,
            corridor_openings=0,
            schedule=[],
        )

    schedule: list[BundledProjectItem] = []
    tot_direct = standalone_setups = 0.0
    for i in model.I:
        for t in model.T:
            if float(pyo.value(model.x[i, t])) > 0.5:
                r = p_map[i]
                cid = str(r.corridor_id)
                dc = float(r.direct_cost_nzd)
                tot_direct += dc
                standalone_setups += float(corridor_setup_cost_nzd.get(cid, 50_000.0))
                schedule.append(
                    BundledProjectItem(
                        corridor_id=cid,
                        year=int(t),
                        project_id=i,
                        sector=str(r.sector).lower(),
                        direct_cost_nzd=round(dc, 2),
                    )
                )

    openings = 0
    tot_setup = 0.0
    for c in model.C:
        for t in model.T:
            if float(pyo.value(model.z[c, t])) > 0.5:
                openings += 1
                tot_setup += float(corridor_setup_cost_nzd.get(c, 50_000.0))

    return DigOnceResult(
        status=meta.termination,
        total_direct_cost_nzd=round(tot_direct, 2),
        total_setup_cost_nzd=round(tot_setup, 2),
        standalone_setup_cost_nzd=round(standalone_setups, 2),
        mobilization_savings_nzd=round(max(0.0, standalone_setups - tot_setup), 2),
        corridor_openings=openings,
        schedule=sorted(schedule, key=lambda item: (item.year, item.corridor_id, item.project_id)),
    )
