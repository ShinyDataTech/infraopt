"""Recipe 6.5 & 6.5b: Multi-utility 'Dig-Once' integrated corridor bundling MILP & sweeps."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class BundledProjectItem(BaseModel):
    corridor_id: str
    year: int
    project_id: str
    sector: str
    direct_cost_dollar: float


class DigOnceResult(BaseModel):
    status: str
    total_direct_cost_dollar: float
    total_setup_cost_dollar: float
    standalone_setup_cost_dollar: float
    mobilization_savings_dollar: float
    corridor_openings: int
    schedule: list[BundledProjectItem]


class DigOnceMultiplierPoint(BaseModel):
    setup_multiplier: float
    corridor_openings: int
    total_setup_cost_dollar: float
    standalone_setup_cost_dollar: float
    mobilization_savings_dollar: float


class DigOnceBudgetPoint(BaseModel):
    annual_budget_dollar: float
    corridor_openings: int
    mobilization_savings_dollar: float
    projects_scheduled: int


class DigOnceComparisonReport(BaseModel):
    integrated_plan: DigOnceResult
    siloed_setup_cost_dollar: float
    siloed_openings: int
    net_savings_vs_siloed_dollar: float
    multiplier_sweep: list[DigOnceMultiplierPoint]
    budget_sweep: list[DigOnceBudgetPoint]


def solve_dig_once_bundling(
    projects_df: pd.DataFrame,
    corridor_setup_cost_dollar: dict[str, float],
    annual_budget_dollar: float,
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
        float(p_map[i].direct_cost_dollar) * model.x[i, t] for i in model.I for t in model.T
    )
    setup_expr = sum(
        float(corridor_setup_cost_dollar.get(c, 50_000.0)) * model.z[c, t]
        for c in model.C
        for t in model.T
    )
    risk_expr = sum(
        float(p_map[i].annual_risk_cost_dollar)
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
        rule=lambda m, t: sum(float(p_map[i].direct_cost_dollar) * m.x[i, t] for i in model.I)
        + sum(float(corridor_setup_cost_dollar.get(c, 50_000.0)) * m.z[c, t] for c in model.C)
        <= annual_budget_dollar,
    )

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return DigOnceResult(
            status=meta.termination,
            total_direct_cost_dollar=0.0,
            total_setup_cost_dollar=0.0,
            standalone_setup_cost_dollar=0.0,
            mobilization_savings_dollar=0.0,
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
                dc = float(r.direct_cost_dollar)
                tot_direct += dc
                standalone_setups += float(corridor_setup_cost_dollar.get(cid, 50_000.0))
                schedule.append(
                    BundledProjectItem(
                        corridor_id=cid,
                        year=int(t),
                        project_id=i,
                        sector=str(r.sector).lower(),
                        direct_cost_dollar=round(dc, 2),
                    )
                )

    openings = 0
    tot_setup = 0.0
    for c in model.C:
        for t in model.T:
            if float(pyo.value(model.z[c, t])) > 0.5:
                openings += 1
                tot_setup += float(corridor_setup_cost_dollar.get(c, 50_000.0))

    return DigOnceResult(
        status=meta.termination,
        total_direct_cost_dollar=round(tot_direct, 2),
        total_setup_cost_dollar=round(tot_setup, 2),
        standalone_setup_cost_dollar=round(standalone_setups, 2),
        mobilization_savings_dollar=round(max(0.0, standalone_setups - tot_setup), 2),
        corridor_openings=openings,
        schedule=sorted(schedule, key=lambda item: (item.year, item.corridor_id, item.project_id)),
    )


def compare_siloed_vs_dig_once_and_budget_sweep(
    projects_df: pd.DataFrame,
    base_setup_cost_dollar: dict[str, float],
    annual_budget_dollar: float = 1_100_000.0,
    horizon_years: int = 5,
    multipliers: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0),
    budgets_dollar: tuple[float, ...] = (650_000.0, 850_000.0, 1_100_000.0, 1_400_000.0, 1_800_000.0),
) -> DigOnceComparisonReport:
    """Recipe 6.5b: Benchmark integrated Dig-Once vs. siloed utility digs plus setup/budget sweeps."""
    integrated = solve_dig_once_bundling(
        projects_df, base_setup_cost_dollar, annual_budget_dollar=annual_budget_dollar, horizon_years=horizon_years
    )
    # Siloed baseline opens each corridor once per scheduled project
    siloed_setups = integrated.standalone_setup_cost_dollar
    siloed_openings = len(integrated.schedule)

    mult_sweep: list[DigOnceMultiplierPoint] = []
    for m in multipliers:
        scaled = {k: v * m for k, v in base_setup_cost_dollar.items()}
        r = solve_dig_once_bundling(
            projects_df, scaled, annual_budget_dollar=annual_budget_dollar, horizon_years=horizon_years
        )
        mult_sweep.append(
            DigOnceMultiplierPoint(
                setup_multiplier=m,
                corridor_openings=r.corridor_openings,
                total_setup_cost_dollar=r.total_setup_cost_dollar,
                standalone_setup_cost_dollar=r.standalone_setup_cost_dollar,
                mobilization_savings_dollar=r.mobilization_savings_dollar,
            )
        )

    bud_sweep: list[DigOnceBudgetPoint] = []
    for b in budgets_dollar:
        r = solve_dig_once_bundling(
            projects_df, base_setup_cost_dollar, annual_budget_dollar=b, horizon_years=horizon_years
        )
        bud_sweep.append(
            DigOnceBudgetPoint(
                annual_budget_dollar=round(b, 2),
                corridor_openings=r.corridor_openings,
                mobilization_savings_dollar=r.mobilization_savings_dollar,
                projects_scheduled=len(r.schedule),
            )
        )

    return DigOnceComparisonReport(
        integrated_plan=integrated,
        siloed_setup_cost_dollar=round(siloed_setups, 2),
        siloed_openings=siloed_openings,
        net_savings_vs_siloed_dollar=round(max(0.0, siloed_setups - integrated.total_setup_cost_dollar), 2),
        multiplier_sweep=mult_sweep,
        budget_sweep=bud_sweep,
    )
