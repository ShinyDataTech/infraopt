"""Recipes 4.10 & 4.10b: 10-year transformer & feeder renewal MILP vs. greedy frontier."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class GridRenewalItem(BaseModel):
    asset_id: str
    year: int
    replace_cost_dollar: float


class GridRenewalResult(BaseModel):
    status: str
    total_spend_dollar: float
    risk_cost_before_dollar: float
    risk_cost_after_dollar: float
    risk_reduction_pct: float
    schedule: list[GridRenewalItem]


class GridRenewalBudgetPoint(BaseModel):
    annual_budget_dollar: float
    status: str
    total_spend_dollar: float
    risk_cost_after_dollar: float
    risk_reduction_pct: float
    assets_replaced: int
    greedy_risk_reduction_pct: float
    milp_advantage_dollar: float


def _greedy_renewal(
    assets_df: pd.DataFrame,
    annual_budget_dollar: float,
    horizon_years: int,
    annual_risk_growth: float,
) -> float:
    """Worst-risk-first greedy baseline returning residual 10-year expected failure risk ($)."""
    remaining = set(assets_df["asset_id"].astype(str).tolist())
    a_map = {str(r.asset_id): r for r in assets_df.itertuples(index=False)}
    residual_risk = 0.0
    for t in range(1, horizon_years + 1):
        scored = []
        for aid in remaining:
            r = a_map[aid]
            risk_t = min(1.0, float(r.fail_prob_per_yr) * ((1.0 + annual_risk_growth) ** (t - 1))) * float(r.consequence_cost_dollar)
            scored.append((risk_t, float(r.replace_cost_dollar), aid))
        scored.sort(reverse=True)
        spent = 0.0
        for risk_t, cost, aid in scored:
            if spent + cost <= annual_budget_dollar + 1e-6:
                spent += cost
                remaining.remove(aid)
            else:
                residual_risk += risk_t
    return residual_risk


def solve_grid_asset_renewal(
    assets_df: pd.DataFrame,
    annual_budget_dollar: float,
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
        c_fail = float(r.consequence_cost_dollar)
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
        rule=lambda m, t: sum(float(a_map[a].replace_cost_dollar) * m.x[a, t] for a in m.A)
        <= annual_budget_dollar,
    )
    if max_assets_per_year is not None:
        model.crew_cap = pyo.Constraint(
            model.T, rule=lambda m, t: sum(m.x[a, t] for a in m.A) <= max_assets_per_year
        )

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return GridRenewalResult(
            status=meta.termination,
            total_spend_dollar=0.0,
            risk_cost_before_dollar=round(risk_before, 2),
            risk_cost_after_dollar=round(risk_before, 2),
            risk_reduction_pct=0.0,
            schedule=[],
        )

    schedule: list[GridRenewalItem] = []
    tot_spend = 0.0
    for a in model.A:
        for t in model.T:
            if float(pyo.value(model.x[a, t])) > 0.5:
                c = float(a_map[a].replace_cost_dollar)
                tot_spend += c
                schedule.append(GridRenewalItem(asset_id=a, year=int(t), replace_cost_dollar=round(c, 2)))

    risk_after = float(pyo.value(model.obj))
    red_pct = ((risk_before - risk_after) / risk_before) * 100.0 if risk_before > 0 else 0.0

    return GridRenewalResult(
        status=meta.termination,
        total_spend_dollar=round(tot_spend, 2),
        risk_cost_before_dollar=round(risk_before, 2),
        risk_cost_after_dollar=round(risk_after, 2),
        risk_reduction_pct=round(red_pct, 1),
        schedule=sorted(schedule, key=lambda item: (item.year, item.asset_id)),
    )


def sweep_grid_renewal_budget_frontier(
    assets_df: pd.DataFrame,
    annual_budgets_dollar: tuple[float, ...] = (
        500_000.0,
        800_000.0,
        1_100_000.0,
        1_500_000.0,
        2_000_000.0,
    ),
    horizon_years: int = 10,
    annual_risk_growth: float = 0.09,
    solver_cfg: SolverConfig | None = None,
) -> list[GridRenewalBudgetPoint]:
    """Sweep annual capital budgets comparing MILP optimal renewal against greedy worst-risk."""
    pts: list[GridRenewalBudgetPoint] = []
    for bdg in annual_budgets_dollar:
        res = solve_grid_asset_renewal(
            assets_df,
            annual_budget_dollar=float(bdg),
            horizon_years=horizon_years,
            annual_risk_growth=annual_risk_growth,
            solver_cfg=solver_cfg,
        )
        greedy_after = _greedy_renewal(assets_df, float(bdg), horizon_years, annual_risk_growth)
        g_red_pct = (
            ((res.risk_cost_before_dollar - greedy_after) / res.risk_cost_before_dollar) * 100.0
            if res.risk_cost_before_dollar > 0
            else 0.0
        )
        adv = max(0.0, greedy_after - res.risk_cost_after_dollar)
        pts.append(
            GridRenewalBudgetPoint(
                annual_budget_dollar=round(float(bdg), 2),
                status=res.status,
                total_spend_dollar=res.total_spend_dollar,
                risk_cost_after_dollar=res.risk_cost_after_dollar,
                risk_reduction_pct=res.risk_reduction_pct,
                assets_replaced=len(res.schedule),
                greedy_risk_reduction_pct=round(g_red_pct, 1),
                milp_advantage_dollar=round(adv, 2),
            )
        )
    return pts
