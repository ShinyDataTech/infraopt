"""Recipe 5.10: Campus building envelope retrofit decarbonization portfolio MILP."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class RetrofitMeasurePlan(BaseModel):
    measure_id: str
    building_id: str
    category: str
    capex_nzd: float
    annual_savings_nzd: float
    annual_co2_t_saved: float


class EnvelopeRetrofitResult(BaseModel):
    status: str
    total_capex_nzd: float
    total_annual_savings_nzd: float
    total_annual_co2_t_saved: float
    simple_payback_yr: float
    selected_measures: list[RetrofitMeasurePlan]


def solve_envelope_retrofit_portfolio(
    measures_df: pd.DataFrame,
    capital_budget_nzd: float = 500_000.0,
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
        expr=sum(float(m_map[m].annual_savings_nzd) * model.x[m] for m in model.M),
        sense=pyo.maximize,
    )
    model.budget = pyo.Constraint(
        expr=sum(float(m_map[m].capex_nzd) * model.x[m] for m in model.M) <= capital_budget_nzd
    )
    if min_co2_t_saved_yr > 0.0:
        model.co2_target = pyo.Constraint(
            expr=sum(float(m_map[m].annual_co2_t_saved) * model.x[m] for m in model.M)
            >= min_co2_t_saved_yr
        )
    if "excl_group" in measures_df.columns:
        model.excl = pyo.ConstraintList()
        for _gname, sub_df in measures_df.dropna(subset=["excl_group"]).groupby("excl_group"):
            g_ids = sub_df["measure_id"].astype(str).tolist()
            if len(g_ids) > 1:
                model.excl.add(sum(model.x[m] for m in g_ids) <= 1)

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return EnvelopeRetrofitResult(
            status=meta.termination,
            total_capex_nzd=0.0,
            total_annual_savings_nzd=0.0,
            total_annual_co2_t_saved=0.0,
            simple_payback_yr=0.0,
            selected_measures=[],
        )

    selected: list[RetrofitMeasurePlan] = []
    tot_cap = tot_sav = tot_co2 = 0.0
    for m in model.M:
        if float(pyo.value(model.x[m])) > 0.5:
            r = m_map[m]
            c, s, e = float(r.capex_nzd), float(r.annual_savings_nzd), float(r.annual_co2_t_saved)
            tot_cap += c
            tot_sav += s
            tot_co2 += e
            selected.append(
                RetrofitMeasurePlan(
                    measure_id=m,
                    building_id=str(r.building_id),
                    category=str(r.category),
                    capex_nzd=round(c, 2),
                    annual_savings_nzd=round(s, 2),
                    annual_co2_t_saved=round(e, 2),
                )
            )

    return EnvelopeRetrofitResult(
        status=meta.termination,
        total_capex_nzd=round(tot_cap, 2),
        total_annual_savings_nzd=round(tot_sav, 2),
        total_annual_co2_t_saved=round(tot_co2, 2),
        simple_payback_yr=round((tot_cap / tot_sav) if tot_sav > 0 else 0.0, 2),
        selected_measures=selected,
    )
