"""Recipe 6.4: Cross-sector 10-year capital allocation MILP."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class CapitalPlanItem(BaseModel):
    project_id: str
    sector: str
    year: int
    capex_nzd: float
    pv_risk_retired_nzd: float


class CrossSectorBudgetResult(BaseModel):
    status: str
    total_spend_nzd: float
    total_pv_risk_retired_nzd: float
    portfolio_bcr: float
    spend_by_sector_nzd: dict[str, float]
    spend_by_year_nzd: dict[int, float]
    schedule: list[CapitalPlanItem]


def solve_cross_sector_capital_allocation(
    projects_df: pd.DataFrame,
    annual_budget_nzd: float,
    horizon_years: int = 10,
    discount_rate: float = 0.05,
    min_sector_share: dict[str, float] | None = None,
    solver_cfg: SolverConfig | None = None,
) -> CrossSectorBudgetResult:
    """Optimize a unified 10-year capital program across transport, water, power, and buildings."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=30.0, mip_rel_gap=0.01)

    p_ids = projects_df["project_id"].astype(str).tolist()
    p_map = {str(r.project_id): r for r in projects_df.itertuples(index=False)}
    sectors = sorted(projects_df["sector"].astype(str).str.lower().unique().tolist())

    pv_benefit: dict[tuple[str, int], float] = {}
    for pid in p_ids:
        r_yr = float(p_map[pid].annual_risk_cost_nzd)
        for t in range(1, horizon_years + 1):
            pv = sum(
                r_yr / ((1.0 + discount_rate) ** (tau - 1)) for tau in range(t, horizon_years + 1)
            )
            pv_benefit[(pid, t)] = pv

    model = pyo.ConcreteModel()
    model.I = pyo.Set(initialize=p_ids)
    model.T = pyo.RangeSet(1, horizon_years)
    model.x = pyo.Var(model.I, model.T, domain=pyo.Binary)

    model.obj = pyo.Objective(
        expr=sum(pv_benefit[(i, t)] * model.x[i, t] for i in model.I for t in model.T),
        sense=pyo.maximize,
    )
    model.once = pyo.Constraint(model.I, rule=lambda m, i: sum(m.x[i, t] for t in m.T) <= 1)
    model.budget = pyo.Constraint(
        model.T,
        rule=lambda m, t: sum(float(p_map[i].capex_nzd) * m.x[i, t] for i in m.I)
        <= annual_budget_nzd,
    )
    model.deadlines = pyo.ConstraintList()
    for pid in p_ids:
        due = getattr(p_map[pid], "deadline_year", None)
        if due is not None and pd.notna(due) and int(due) <= horizon_years:
            model.deadlines.add(sum(model.x[pid, t] for t in range(1, int(due) + 1)) == 1)

    if min_sector_share:
        total_spend_expr = sum(
            float(p_map[i].capex_nzd) * model.x[i, t] for i in model.I for t in model.T
        )
        model.sector_floors = pyo.ConstraintList()
        for sec, share in min_sector_share.items():
            sec_low = sec.lower()
            if sec_low in sectors and share > 0.0:
                sec_ids = [i for i in p_ids if str(p_map[i].sector).lower() == sec_low]
                sec_spend = sum(
                    float(p_map[i].capex_nzd) * model.x[i, t] for i in sec_ids for t in model.T
                )
                model.sector_floors.add(sec_spend >= float(share) * total_spend_expr)

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return CrossSectorBudgetResult(
            status=meta.termination,
            total_spend_nzd=0.0,
            total_pv_risk_retired_nzd=0.0,
            portfolio_bcr=0.0,
            spend_by_sector_nzd={},
            spend_by_year_nzd={},
            schedule=[],
        )

    schedule: list[CapitalPlanItem] = []
    by_sector: dict[str, float] = {s: 0.0 for s in sectors}
    by_year: dict[int, float] = {t: 0.0 for t in range(1, horizon_years + 1)}
    tot_spend = tot_pv = 0.0
    for i in model.I:
        for t in model.T:
            if float(pyo.value(model.x[i, t])) > 0.5:
                sec = str(p_map[i].sector).lower()
                cap = float(p_map[i].capex_nzd)
                pv = pv_benefit[(i, t)]
                tot_spend += cap
                tot_pv += pv
                by_sector[sec] = by_sector.get(sec, 0.0) + cap
                by_year[int(t)] += cap
                schedule.append(
                    CapitalPlanItem(
                        project_id=i,
                        sector=sec,
                        year=int(t),
                        capex_nzd=round(cap, 2),
                        pv_risk_retired_nzd=round(pv, 2),
                    )
                )

    return CrossSectorBudgetResult(
        status=meta.termination,
        total_spend_nzd=round(tot_spend, 2),
        total_pv_risk_retired_nzd=round(tot_pv, 2),
        portfolio_bcr=round((tot_pv / tot_spend) if tot_spend > 0 else 0.0, 3),
        spend_by_sector_nzd={k: round(v, 2) for k, v in by_sector.items()},
        spend_by_year_nzd={k: round(v, 2) for k, v in by_year.items()},
        schedule=sorted(schedule, key=lambda item: (item.year, item.sector, item.project_id)),
    )
