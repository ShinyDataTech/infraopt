"""Recipe 4.10: 10-year transformer and feeder renewal portfolio MILP."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class GridRenewalItem(BaseModel):
    asset_id: str
    year: int
    replace_cost_nzd: float


class GridRenewalResult(BaseModel):
    status: str
    total_spend_nzd: float
    risk_cost_before_nzd: float
    risk_cost_after_nzd: float
    risk_reduction_pct: float
    schedule: list[GridRenewalItem]


def solve_grid_asset_renewal(
    assets_df: pd.DataFrame,
    annual_budget_nzd: float,
    horizon_years: int = 10,
    annual_risk_growth: float = 0.09,
    max_assets_per_year: int | None = None,
    solver_cfg: SolverConfig | None = None,
) -> GridRenewalResult:
    """Optimize a multi-year transformer and feeder renewal program under annual budgets."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=30.0, mip_rel_gap=0.01)
    assets = assets_df["asset_id"].astype(str).tolist()
    a_map = {str(r.asset_id): r for r in assets_df.itertuples(index=False)}

    risk_cost: dict[tuple[str, int], float] = {}
    risk_before = 0.0
    for aid in assets:
        r = a_map[aid]
        p_fail = float(r.fail_prob_per_yr)
        c_fail = float(r.consequence_cost_nzd)
        for t in range(1, horizon_years + 1):
            expected = min(1.0, p_fail * ((1.0 + annual_risk_growth) ** (t - 1))) * c_fail
            risk_cost[(aid, t)] = expected
            risk_before += expected

    model = pyo.ConcreteModel()
    model.A = pyo.Set(initialize=assets)
    model.T = pyo.RangeSet(1, horizon_years)
    model.x = pyo.Var(model.A, model.T, domain=pyo.Binary)

    model.obj = pyo.Objective(
        expr=sum(
            risk_cost[(a, t)] * (1.0 - sum(model.x[a, tau] for tau in range(1, t + 1)))
            for a in model.A
            for t in model.T
        ),
        sense=pyo.minimize,
    )
    model.one_rep = pyo.Constraint(
        model.A, rule=lambda m, a: sum(m.x[a, t] for t in m.T) <= 1
    )
    model.budget = pyo.Constraint(
        model.T,
        rule=lambda m, t: sum(float(a_map[a].replace_cost_nzd) * m.x[a, t] for a in m.A)
        <= annual_budget_nzd,
    )
    if max_assets_per_year is not None:
        model.crew_cap = pyo.Constraint(
            model.T, rule=lambda m, t: sum(m.x[a, t] for a in m.A) <= max_assets_per_year
        )

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return GridRenewalResult(
            status=meta.termination,
            total_spend_nzd=0.0,
            risk_cost_before_nzd=round(risk_before, 2),
            risk_cost_after_nzd=round(risk_before, 2),
            risk_reduction_pct=0.0,
            schedule=[],
        )

    schedule: list[GridRenewalItem] = []
    tot_spend = 0.0
    for a in model.A:
        for t in model.T:
            if float(pyo.value(model.x[a, t])) > 0.5:
                c = float(a_map[a].replace_cost_nzd)
                tot_spend += c
                schedule.append(GridRenewalItem(asset_id=a, year=int(t), replace_cost_nzd=round(c, 2)))

    risk_after = float(pyo.value(model.obj))
    red_pct = ((risk_before - risk_after) / risk_before) * 100.0 if risk_before > 0 else 0.0

    return GridRenewalResult(
        status=meta.termination,
        total_spend_nzd=round(tot_spend, 2),
        risk_cost_before_nzd=round(risk_before, 2),
        risk_cost_after_nzd=round(risk_after, 2),
        risk_reduction_pct=round(red_pct, 1),
        schedule=sorted(schedule, key=lambda item: (item.year, item.asset_id)),
    )
