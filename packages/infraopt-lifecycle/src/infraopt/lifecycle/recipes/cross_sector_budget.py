"""Recipe 6.4 & 6.4b: Cross-sector 10-year capital allocation MILP, greedy benchmark & equity floors."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class CapitalPlanItem(BaseModel):
    project_id: str
    sector: str
    year: int
    capex_dollar: float
    pv_risk_retired_dollar: float


class CrossSectorBudgetResult(BaseModel):
    status: str
    total_spend_dollar: float
    total_pv_risk_retired_dollar: float
    portfolio_bcr: float
    spend_by_sector_dollar: dict[str, float]
    spend_by_year_dollar: dict[int, float]
    schedule: list[CapitalPlanItem]


class BudgetFrontierPoint(BaseModel):
    annual_budget_dollar: float
    milp_pv_risk_retired_dollar: float
    greedy_pv_risk_retired_dollar: float
    milp_advantage_dollar: float
    portfolio_bcr: float


class EquityFloorPoint(BaseModel):
    min_share_pct: float
    status: str
    total_pv_risk_retired_dollar: float
    price_of_equity_dollar: float
    portfolio_bcr: float


class CrossSectorSensitivityReport(BaseModel):
    base_plan: CrossSectorBudgetResult
    budget_frontier: list[BudgetFrontierPoint]
    equity_floor_sweep: list[EquityFloorPoint]


def solve_cross_sector_capital_allocation(
    projects_df: pd.DataFrame,
    annual_budget_dollar: float,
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
        r_yr = float(p_map[pid].annual_risk_cost_dollar)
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
        rule=lambda m, t: sum(float(p_map[i].capex_dollar) * m.x[i, t] for i in m.I)
        <= annual_budget_dollar,
    )
    model.deadlines = pyo.ConstraintList()
    for pid in p_ids:
        due = getattr(p_map[pid], "deadline_year", None)
        if due is not None and pd.notna(due) and int(due) <= horizon_years:
            model.deadlines.add(sum(model.x[pid, t] for t in range(1, int(due) + 1)) == 1)

    if min_sector_share:
        total_spend_expr = sum(
            float(p_map[i].capex_dollar) * model.x[i, t] for i in model.I for t in model.T
        )
        model.sector_floors = pyo.ConstraintList()
        for sec, share in min_sector_share.items():
            sec_low = sec.lower()
            if sec_low in sectors and share > 0.0:
                sec_ids = [i for i in p_ids if str(p_map[i].sector).lower() == sec_low]
                sec_spend = sum(
                    float(p_map[i].capex_dollar) * model.x[i, t] for i in sec_ids for t in model.T
                )
                model.sector_floors.add(sec_spend >= float(share) * total_spend_expr)

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return CrossSectorBudgetResult(
            status=meta.termination,
            total_spend_dollar=0.0,
            total_pv_risk_retired_dollar=0.0,
            portfolio_bcr=0.0,
            spend_by_sector_dollar={},
            spend_by_year_dollar={},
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
                cap = float(p_map[i].capex_dollar)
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
                        capex_dollar=round(cap, 2),
                        pv_risk_retired_dollar=round(pv, 2),
                    )
                )

    return CrossSectorBudgetResult(
        status=meta.termination,
        total_spend_dollar=round(tot_spend, 2),
        total_pv_risk_retired_dollar=round(tot_pv, 2),
        portfolio_bcr=round((tot_pv / tot_spend) if tot_spend > 0 else 0.0, 3),
        spend_by_sector_dollar={k: round(v, 2) for k, v in by_sector.items()},
        spend_by_year_dollar={k: round(v, 2) for k, v in by_year.items()},
        schedule=sorted(schedule, key=lambda item: (item.year, item.sector, item.project_id)),
    )


def _greedy_bcr_schedule_pv(
    projects_df: pd.DataFrame,
    annual_budget_dollar: float,
    horizon_years: int,
    discount_rate: float,
) -> float:
    """Rank by annual risk / CapEx (mandatory deadlines first) and pack earliest feasible year."""
    df = projects_df.copy()
    df["has_dl"] = df["deadline_year"].notna().astype(int) if "deadline_year" in df.columns else 0
    df["dl_sort"] = df["deadline_year"].fillna(999).astype(int) if "deadline_year" in df.columns else 999
    df["ratio"] = df["annual_risk_cost_dollar"] / df["capex_dollar"]
    df = df.sort_values(["has_dl", "dl_sort", "ratio"], ascending=[False, True, False])

    rem = {t: float(annual_budget_dollar) for t in range(1, horizon_years + 1)}
    tot_pv = 0.0
    for r in df.itertuples(index=False):
        cap = float(r.capex_dollar)
        r_yr = float(r.annual_risk_cost_dollar)
        for t in range(1, horizon_years + 1):
            if rem[t] >= cap - 1e-6:
                rem[t] -= cap
                tot_pv += sum(
                    r_yr / ((1.0 + discount_rate) ** (tau - 1)) for tau in range(t, horizon_years + 1)
                )
                break
    return round(tot_pv, 2)


def sweep_cross_sector_budget_and_equity_floors(
    projects_df: pd.DataFrame,
    base_budget_dollar: float = 2_000_000.0,
    budgets_dollar: tuple[float, ...] = (1_400_000.0, 1_700_000.0, 2_000_000.0, 2_400_000.0, 2_900_000.0),
    equity_shares: tuple[float, ...] = (0.0, 0.10, 0.15, 0.20, 0.24),
    horizon_years: int = 10,
    discount_rate: float = 0.05,
) -> CrossSectorSensitivityReport:
    """Recipe 6.4b: Sweep unified budget (MILP vs. greedy BCR) and quantify price of sector equity."""
    base_plan = solve_cross_sector_capital_allocation(
        projects_df, annual_budget_dollar=base_budget_dollar, horizon_years=horizon_years, discount_rate=discount_rate
    )
    frontier: list[BudgetFrontierPoint] = []
    for b in budgets_dollar:
        res = solve_cross_sector_capital_allocation(
            projects_df, annual_budget_dollar=b, horizon_years=horizon_years, discount_rate=discount_rate
        )
        gr = _greedy_bcr_schedule_pv(projects_df, b, horizon_years, discount_rate)
        frontier.append(
            BudgetFrontierPoint(
                annual_budget_dollar=round(b, 2),
                milp_pv_risk_retired_dollar=res.total_pv_risk_retired_dollar,
                greedy_pv_risk_retired_dollar=gr,
                milp_advantage_dollar=round(res.total_pv_risk_retired_dollar - gr, 2),
                portfolio_bcr=res.portfolio_bcr,
            )
        )

    sectors = sorted(projects_df["sector"].astype(str).str.lower().unique().tolist())
    eq_points: list[EquityFloorPoint] = []
    unconstrained_pv = base_plan.total_pv_risk_retired_dollar
    for sh in equity_shares:
        floors = {s: sh for s in sectors} if sh > 0.0 else None
        res = solve_cross_sector_capital_allocation(
            projects_df,
            annual_budget_dollar=base_budget_dollar,
            horizon_years=horizon_years,
            discount_rate=discount_rate,
            min_sector_share=floors,
        )
        price = (unconstrained_pv - res.total_pv_risk_retired_dollar) if res.total_pv_risk_retired_dollar > 0 else 0.0
        eq_points.append(
            EquityFloorPoint(
                min_share_pct=round(sh * 100.0, 1),
                status=res.status,
                total_pv_risk_retired_dollar=res.total_pv_risk_retired_dollar,
                price_of_equity_dollar=round(max(0.0, price), 2),
                portfolio_bcr=res.portfolio_bcr,
            )
        )

    return CrossSectorSensitivityReport(
        base_plan=base_plan,
        budget_frontier=frontier,
        equity_floor_sweep=eq_points,
    )
