"""Recipe 5.6: 10-year building seismic retrofit portfolio MILP."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class RetrofitPlanItem(BaseModel):
    building_id: str
    year: int
    nbs_pct_before: float
    retrofit_cost_nzd: float


class SeismicRetrofitResult(BaseModel):
    status: str
    total_spend_nzd: float
    risk_before_nzd: float
    risk_after_nzd: float
    risk_reduction_pct: float
    schedule: list[RetrofitPlanItem]


def solve_seismic_retrofit_portfolio(
    buildings_df: pd.DataFrame,
    annual_budget_nzd: float,
    horizon_years: int = 10,
    solver_cfg: SolverConfig | None = None,
) -> SeismicRetrofitResult:
    """Optimize a multi-year building seismic retrofit program under annual budgets & deadlines."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=30.0, mip_rel_gap=0.01)
    bldgs = buildings_df["building_id"].astype(str).tolist()
    b_map = {str(r.building_id): r for r in buildings_df.itertuples(index=False)}
    risk_before = sum(float(b_map[b].annual_risk_cost_nzd) * horizon_years for b in bldgs)

    model = pyo.ConcreteModel()
    model.B = pyo.Set(initialize=bldgs)
    model.T = pyo.RangeSet(1, horizon_years)
    model.x = pyo.Var(model.B, model.T, domain=pyo.Binary)

    model.obj = pyo.Objective(
        expr=sum(
            float(b_map[b].annual_risk_cost_nzd)
            * (1.0 - sum(model.x[b, tau] for tau in range(1, t + 1)))
            for b in model.B
            for t in model.T
        ),
        sense=pyo.minimize,
    )
    model.one_ret = pyo.Constraint(
        model.B, rule=lambda m, b: sum(m.x[b, t] for t in m.T) <= 1
    )
    model.budget = pyo.Constraint(
        model.T,
        rule=lambda m, t: sum(float(b_map[b].retrofit_cost_nzd) * m.x[b, t] for b in m.B)
        <= annual_budget_nzd,
    )
    model.deadlines = pyo.ConstraintList()
    for b in model.B:
        due = b_map[b].deadline_year
        if pd.notna(due) and int(due) <= horizon_years:
            model.deadlines.add(sum(model.x[b, t] for t in range(1, int(due) + 1)) == 1)

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return SeismicRetrofitResult(
            status=meta.termination,
            total_spend_nzd=0.0,
            risk_before_nzd=round(risk_before, 2),
            risk_after_nzd=round(risk_before, 2),
            risk_reduction_pct=0.0,
            schedule=[],
        )

    schedule: list[RetrofitPlanItem] = []
    tot_spend = 0.0
    for b in model.B:
        for t in model.T:
            if float(pyo.value(model.x[b, t])) > 0.5:
                c = float(b_map[b].retrofit_cost_nzd)
                tot_spend += c
                schedule.append(
                    RetrofitPlanItem(
                        building_id=b,
                        year=int(t),
                        nbs_pct_before=float(b_map[b].nbs_pct),
                        retrofit_cost_nzd=round(c, 2),
                    )
                )

    risk_after = float(pyo.value(model.obj))
    red_pct = ((risk_before - risk_after) / risk_before) * 100.0 if risk_before > 0 else 0.0

    return SeismicRetrofitResult(
        status=meta.termination,
        total_spend_nzd=round(tot_spend, 2),
        risk_before_nzd=round(risk_before, 2),
        risk_after_nzd=round(risk_after, 2),
        risk_reduction_pct=round(red_pct, 1),
        schedule=sorted(schedule, key=lambda item: (item.year, item.building_id)),
    )
