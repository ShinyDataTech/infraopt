"""Recipe 3.10: 10-year buried water main renewal portfolio MILP vs. greedy & frontier."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class RenewalPlanItem(BaseModel):
    pipe_id: str
    year: int
    length_m: float
    replace_cost_dollar: float


class MainRenewalResult(BaseModel):
    status: str
    total_spend_dollar: float
    risk_cost_before_dollar: float
    risk_cost_after_dollar: float
    risk_reduction_pct: float
    schedule: list[RenewalPlanItem]


class RenewalBudgetPoint(BaseModel):
    annual_budget_dollar: float
    status: str
    total_spend_dollar: float
    risk_cost_after_dollar: float
    risk_reduction_pct: float
    pipes_replaced: int
    greedy_risk_reduction_pct: float
    milp_advantage_dollar: float


def solve_water_main_renewal(
    pipes_df: pd.DataFrame,
    annual_budget_dollar: float,
    horizon_years: int = 10,
    annual_break_growth: float = 0.08,
    max_length_per_year_m: float | None = None,
    solver_cfg: SolverConfig | None = None,
) -> MainRenewalResult:
    """Optimize a multi-year buried water main renewal program under annual budgets."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=30.0, mip_rel_gap=0.01)
    pipes = pipes_df["pipe_id"].astype(str).tolist()
    p_map = {str(r.pipe_id): r for r in pipes_df.itertuples(index=False)}

    risk_cost: dict[tuple[str, int], float] = {}
    risk_before = 0.0
    for pid in pipes:
        r = p_map[pid]
        base_rate = float(r.breaks_per_yr)
        fail_cost = float(r.cost_per_break_dollar)
        for t in range(1, horizon_years + 1):
            expected = base_rate * ((1.0 + annual_break_growth) ** (t - 1)) * fail_cost
            risk_cost[(pid, t)] = expected
            risk_before += expected

    model = pyo.ConcreteModel()
    model.I = pyo.Set(initialize=pipes)
    model.T = pyo.RangeSet(1, horizon_years)
    model.x = pyo.Var(model.I, model.T, domain=pyo.Binary)

    model.obj = pyo.Objective(
        expr=sum(
            risk_cost[(i, t)] * (1.0 - sum(model.x[i, tau] for tau in range(1, t + 1)))
            for i in model.I
            for t in model.T
        ),
        sense=pyo.minimize,
    )
    model.one_rep = pyo.Constraint(
        model.I, rule=lambda m, i: sum(m.x[i, t] for t in m.T) <= 1
    )
    model.budget = pyo.Constraint(
        model.T,
        rule=lambda m, t: sum(float(p_map[i].replace_cost_dollar) * m.x[i, t] for i in m.I)
        <= annual_budget_dollar,
    )
    if max_length_per_year_m is not None:
        model.len_cap = pyo.Constraint(
            model.T,
            rule=lambda m, t: sum(float(p_map[i].length_m) * m.x[i, t] for i in m.I)
            <= max_length_per_year_m,
        )

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return MainRenewalResult(
            status=meta.termination,
            total_spend_dollar=0.0,
            risk_cost_before_dollar=round(risk_before, 2),
            risk_cost_after_dollar=round(risk_before, 2),
            risk_reduction_pct=0.0,
            schedule=[],
        )

    schedule: list[RenewalPlanItem] = []
    tot_spend = 0.0
    for i in model.I:
        for t in model.T:
            if float(pyo.value(model.x[i, t])) > 0.5:
                c = float(p_map[i].replace_cost_dollar)
                tot_spend += c
                schedule.append(
                    RenewalPlanItem(
                        pipe_id=i,
                        year=int(t),
                        length_m=float(p_map[i].length_m),
                        replace_cost_dollar=round(c, 2),
                    )
                )

    risk_after = float(pyo.value(model.obj))
    red_pct = ((risk_before - risk_after) / risk_before) * 100.0 if risk_before > 0 else 0.0

    return MainRenewalResult(
        status=meta.termination,
        total_spend_dollar=round(tot_spend, 2),
        risk_cost_before_dollar=round(risk_before, 2),
        risk_cost_after_dollar=round(risk_after, 2),
        risk_reduction_pct=round(red_pct, 1),
        schedule=sorted(schedule, key=lambda item: (item.year, item.pipe_id)),
    )


def _greedy_renewal_risk(
    pipes_df: pd.DataFrame,
    annual_budget_dollar: float,
    horizon_years: int = 10,
    annual_break_growth: float = 0.08,
) -> tuple[float, float]:
    """Simple break-rate priority heuristic (highest breaks/yr first within annual cap)."""
    ranked = pipes_df.sort_values("breaks_per_yr", ascending=False).reset_index(drop=True)
    replaced_yr: dict[str, int] = {}
    for t in range(1, horizon_years + 1):
        rem = annual_budget_dollar
        for r in ranked.itertuples(index=False):
            pid = str(r.pipe_id)
            if pid in replaced_yr:
                continue
            cost = float(r.replace_cost_dollar)
            if cost <= rem:
                replaced_yr[pid] = t
                rem -= cost

    risk_before = 0.0
    risk_after = 0.0
    for r in ranked.itertuples(index=False):
        pid = str(r.pipe_id)
        for t in range(1, horizon_years + 1):
            exp = float(r.breaks_per_yr) * ((1.0 + annual_break_growth) ** (t - 1)) * float(r.cost_per_break_dollar)
            risk_before += exp
            if pid not in replaced_yr or t < replaced_yr[pid]:
                risk_after += exp
    red_pct = ((risk_before - risk_after) / risk_before) * 100.0 if risk_before > 0 else 0.0
    return risk_after, round(red_pct, 1)


def sweep_renewal_budget_frontier(
    pipes_df: pd.DataFrame,
    budgets_dollar: tuple[float, ...] = (250_000.0, 350_000.0, 450_000.0, 600_000.0, 800_000.0),
    horizon_years: int = 10,
    annual_break_growth: float = 0.08,
    solver_cfg: SolverConfig | None = None,
) -> list[RenewalBudgetPoint]:
    """Sweep annual capital budgets comparing MILP optimal renewal vs. greedy break-rate rule."""
    out: list[RenewalBudgetPoint] = []
    for b in budgets_dollar:
        milp = solve_water_main_renewal(
            pipes_df, float(b), horizon_years=horizon_years,
            annual_break_growth=annual_break_growth, solver_cfg=solver_cfg,
        )
        g_after, g_pct = _greedy_renewal_risk(
            pipes_df, float(b), horizon_years=horizon_years,
            annual_break_growth=annual_break_growth,
        )
        out.append(
            RenewalBudgetPoint(
                annual_budget_dollar=float(b),
                status=milp.status,
                total_spend_dollar=milp.total_spend_dollar,
                risk_cost_after_dollar=milp.risk_cost_after_dollar,
                risk_reduction_pct=milp.risk_reduction_pct,
                pipes_replaced=len(milp.schedule),
                greedy_risk_reduction_pct=g_pct,
                milp_advantage_dollar=round(max(0.0, g_after - milp.risk_cost_after_dollar), 2),
            )
        )
    return out
