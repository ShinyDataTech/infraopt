"""Recipe 3.7: Budgeted Maximal Covering Location Problem (MCLP) & N-1 redundancy."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class SensorPlacementResult(BaseModel):
    status: str
    selected_sites: list[str]
    total_cost_dollar: float
    total_weight_covered: float
    coverage_pct: float
    uncovered_events: list[str]


class SensorBudgetCurvePoint(BaseModel):
    budget_dollar: float
    status: str
    selected_sites: list[str]
    sensor_count: int
    total_cost_dollar: float
    coverage_pct: float
    n1_redundant_pct: float


def solve_sensor_placement_mclp(
    events_df: pd.DataFrame,
    sites_df: pd.DataFrame,
    coverage_map: dict[str, list[str]],
    budget_dollar: float = 50_000.0,
    max_sensors: int | None = None,
    min_sensors_per_event: int = 1,
    solver_cfg: SolverConfig | None = None,
) -> SensorPlacementResult:
    """Select optimal pressure/quality sensor sites maximizing weighted event coverage."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    events = events_df["event_id"].astype(str).tolist()
    sites = sites_df["site_id"].astype(str).tolist()
    weight_map = {str(r.event_id): float(r.risk_weight) for r in events_df.itertuples(index=False)}
    cost_map = {
        str(r.site_id): float(r.install_cost_dollar) for r in sites_df.itertuples(index=False)
    }
    total_weight = sum(weight_map.values())

    model = pyo.ConcreteModel()
    model.I = pyo.Set(initialize=events)
    model.J = pyo.Set(initialize=sites)
    model.x = pyo.Var(model.J, domain=pyo.Binary)
    model.z = pyo.Var(model.I, domain=pyo.Binary)

    model.obj = pyo.Objective(
        expr=sum(weight_map[i] * model.z[i] for i in model.I), sense=pyo.maximize
    )
    model.cover = pyo.Constraint(
        model.I,
        rule=lambda m, i: min_sensors_per_event * m.z[i]
        <= sum(m.x[j] for j in coverage_map.get(i, []) if j in cost_map),
    )
    model.budget = pyo.Constraint(
        expr=sum(cost_map[j] * model.x[j] for j in model.J) <= budget_dollar
    )
    if max_sensors is not None:
        model.count_cap = pyo.Constraint(expr=sum(model.x[j] for j in model.J) <= max_sensors)

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return SensorPlacementResult(
            status=meta.termination,
            selected_sites=[],
            total_cost_dollar=0.0,
            total_weight_covered=0.0,
            coverage_pct=0.0,
            uncovered_events=events,
        )

    selected = sorted(j for j in model.J if float(pyo.value(model.x[j])) > 0.5)
    covered_events = [i for i in model.I if float(pyo.value(model.z[i])) > 0.5]
    uncovered = sorted(i for i in model.I if i not in covered_events)
    covered_w = sum(weight_map[i] for i in covered_events)
    tot_cost = sum(cost_map[j] for j in selected)
    cov_pct = (covered_w / total_weight) * 100.0 if total_weight > 0 else 0.0

    return SensorPlacementResult(
        status=meta.termination,
        selected_sites=selected,
        total_cost_dollar=round(tot_cost, 2),
        total_weight_covered=round(covered_w, 2),
        coverage_pct=round(cov_pct, 1),
        uncovered_events=uncovered,
    )


def sweep_sensor_budget_curve(
    events_df: pd.DataFrame,
    sites_df: pd.DataFrame,
    coverage_map: dict[str, list[str]],
    budgets_dollar: tuple[float, ...] = (25_000.0, 45_000.0, 65_000.0, 85_000.0, 110_000.0, 140_000.0),
    solver_cfg: SolverConfig | None = None,
) -> list[SensorBudgetCurvePoint]:
    """Trace risk coverage (%) and N-1 redundant coverage (%) across sensor budgets."""
    out: list[SensorBudgetCurvePoint] = []
    for b in budgets_dollar:
        r1 = solve_sensor_placement_mclp(
            events_df, sites_df, coverage_map, budget_dollar=float(b), min_sensors_per_event=1, solver_cfg=solver_cfg
        )
        r2 = solve_sensor_placement_mclp(
            events_df, sites_df, coverage_map, budget_dollar=float(b), min_sensors_per_event=2, solver_cfg=solver_cfg
        )
        out.append(
            SensorBudgetCurvePoint(
                budget_dollar=float(b),
                status=r1.status,
                selected_sites=r1.selected_sites,
                sensor_count=len(r1.selected_sites),
                total_cost_dollar=r1.total_cost_dollar,
                coverage_pct=r1.coverage_pct,
                n1_redundant_pct=r2.coverage_pct,
            )
        )
    return out
