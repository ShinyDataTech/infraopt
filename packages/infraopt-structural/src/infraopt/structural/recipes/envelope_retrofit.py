"""Recipes 5.10 & 5.10b: Campus envelope retrofit MILP vs. shortest-payback greedy frontier."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class RetrofitMeasurePlan(BaseModel):
    measure_id: str
    building_id: str
    category: str
    capex_dollar: float
    annual_savings_dollar: float
    annual_co2_t_saved: float


class EnvelopeRetrofitResult(BaseModel):
    status: str
    total_capex_dollar: float
    total_annual_savings_dollar: float
    total_annual_co2_t_saved: float
    simple_payback_yr: float
    selected_measures: list[RetrofitMeasurePlan]


class EnvelopeBudgetPoint(BaseModel):
    capital_budget_dollar: float
    status: str
    total_capex_dollar: float
    total_annual_savings_dollar: float
    total_annual_co2_t_saved: float
    simple_payback_yr: float
    greedy_annual_savings_dollar: float
    milp_advantage_dollar: float


def _greedy_shortest_payback(measures_df: pd.DataFrame, budget: float) -> float:
    """Rank measures by shortest simple payback respecting exclusive groups."""
    rows = list(measures_df.itertuples(index=False))
    rows.sort(key=lambda r: float(r.capex_dollar) / max(float(r.annual_savings_dollar), 1e-6))
    used_groups: set[str] = set()
    spent = 0.0
    savings = 0.0
    for r in rows:
        grp = getattr(r, "excl_group", None)
        grp_s = str(grp) if pd.notna(grp) and str(grp).strip() else ""
        if grp_s and grp_s in used_groups:
            continue
        c = float(r.capex_dollar)
        if spent + c <= budget + 1e-6:
            spent += c
            savings += float(r.annual_savings_dollar)
            if grp_s:
                used_groups.add(grp_s)
    return savings


def solve_envelope_retrofit_portfolio(
    measures_df: pd.DataFrame,
    capital_budget_dollar: float = 500_000.0,
    min_co2_t_saved_yr: float = 0.0,
    solver_cfg: SolverConfig | None = None,
) -> EnvelopeRetrofitResult:
    """Select the optimal bundle of building envelope and energy retrofits under budget & CO2 caps."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    m_ids = measures_df["measure_id"].astype(str).tolist()
    m_map = {str(r.measure_id): r for r in measures_df.itertuples(index=False)}

    model = pyo.ConcreteModel()
    model.M = pyo.Set(initialize=m_ids)
    model.x = pyo.Var(model.M, domain=pyo.Binary)

    model.obj = pyo.Objective(
        expr=sum(float(m_map[m].annual_savings_dollar) * model.x[m] for m in model.M),
        sense=pyo.maximize,
    )
    model.budget = pyo.Constraint(
        expr=sum(float(m_map[m].capex_dollar) * model.x[m] for m in model.M) <= capital_budget_dollar
    )
    if min_co2_t_saved_yr > 0.0:
        model.co2_target = pyo.Constraint(
            expr=sum(float(m_map[m].annual_co2_t_saved) * model.x[m] for m in model.M)
            >= min_co2_t_saved_yr
        )
    if "excl_group" in measures_df.columns:
        model.excl = pyo.ConstraintList()
        cleaned = measures_df.copy()
        cleaned["_grp"] = cleaned["excl_group"].fillna("").astype(str).str.strip()
        for _gname, sub_df in cleaned[cleaned["_grp"] != ""].groupby("_grp"):
            g_ids = sub_df["measure_id"].astype(str).tolist()
            if len(g_ids) > 1:
                model.excl.add(sum(model.x[m] for m in g_ids) <= 1)

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return EnvelopeRetrofitResult(
            status=meta.termination,
            total_capex_dollar=0.0,
            total_annual_savings_dollar=0.0,
            total_annual_co2_t_saved=0.0,
            simple_payback_yr=0.0,
            selected_measures=[],
        )

    selected: list[RetrofitMeasurePlan] = []
    tot_cap = tot_sav = tot_co2 = 0.0
    for m in model.M:
        if float(pyo.value(model.x[m])) > 0.5:
            r = m_map[m]
            c, s, e = float(r.capex_dollar), float(r.annual_savings_dollar), float(r.annual_co2_t_saved)
            tot_cap += c
            tot_sav += s
            tot_co2 += e
            selected.append(
                RetrofitMeasurePlan(
                    measure_id=m,
                    building_id=str(r.building_id),
                    category=str(r.category),
                    capex_dollar=round(c, 2),
                    annual_savings_dollar=round(s, 2),
                    annual_co2_t_saved=round(e, 2),
                )
            )

    return EnvelopeRetrofitResult(
        status=meta.termination,
        total_capex_dollar=round(tot_cap, 2),
        total_annual_savings_dollar=round(tot_sav, 2),
        total_annual_co2_t_saved=round(tot_co2, 2),
        simple_payback_yr=round((tot_cap / tot_sav) if tot_sav > 0 else 0.0, 2),
        selected_measures=selected,
    )


def sweep_envelope_budget_and_carbon_pareto(
    measures_df: pd.DataFrame,
    budgets_dollar: tuple[float, ...] = (250_000.0, 400_000.0, 600_000.0, 800_000.0, 1_000_000.0, 1_300_000.0),
    min_co2_t_saved_yr: float = 0.0,
    solver_cfg: SolverConfig | None = None,
) -> list[EnvelopeBudgetPoint]:
    """Sweep capital budgets comparing MILP optimal bundles against shortest-payback greedy."""
    pts: list[EnvelopeBudgetPoint] = []
    for bdg in budgets_dollar:
        r = solve_envelope_retrofit_portfolio(
            measures_df, capital_budget_dollar=float(bdg),
            min_co2_t_saved_yr=min_co2_t_saved_yr, solver_cfg=solver_cfg,
        )
        g_sav = _greedy_shortest_payback(measures_df, float(bdg))
        adv = max(0.0, r.total_annual_savings_dollar - g_sav) if r.status.lower() in {"optimal", "feasible"} else 0.0
        pts.append(
            EnvelopeBudgetPoint(
                capital_budget_dollar=round(float(bdg), 2),
                status=r.status,
                total_capex_dollar=r.total_capex_dollar,
                total_annual_savings_dollar=r.total_annual_savings_dollar,
                total_annual_co2_t_saved=r.total_annual_co2_t_saved,
                simple_payback_yr=r.simple_payback_yr,
                greedy_annual_savings_dollar=round(g_sav, 2),
                milp_advantage_dollar=round(adv, 2),
            )
        )
    return pts
