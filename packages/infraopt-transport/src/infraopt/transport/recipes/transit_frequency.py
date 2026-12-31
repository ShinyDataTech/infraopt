"""Recipe 2.7: Discrete clock-face transit headway setting MILP."""

import math

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class LineFrequencyPlan(BaseModel):
    line_id: str
    headway_min: float
    buses_required: int
    avg_wait_min: float
    hourly_pax: float


class FrequencySettingResult(BaseModel):
    status: str
    total_fleet_used: int
    total_wait_cost_nzd_h: float
    total_op_cost_nzd_h: float
    plans: list[LineFrequencyPlan]


def solve_transit_frequencies(
    lines_df: pd.DataFrame,
    candidate_headways_min: list[float] | None = None,
    max_fleet_size: int = 45,
    bus_capacity_pax: int = 65,
    value_of_wait_nzd_h: float = 22.0,
    op_cost_per_bus_h: float = 110.0,
    solver_cfg: SolverConfig | None = None,
) -> FrequencySettingResult:
    """Select optimal discrete headways for all transit lines under a shared fleet cap."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    headways = candidate_headways_min or [5.0, 7.5, 10.0, 12.0, 15.0, 20.0, 30.0, 60.0]

    lines = lines_df["line_id"].astype(str).tolist()
    row_map = {str(r.line_id): r for r in lines_df.itertuples(index=False)}

    valid_pairs: list[tuple[str, int]] = []
    fleet_req: dict[tuple[str, int], int] = {}
    wait_cost: dict[tuple[str, int], float] = {}
    op_cost: dict[tuple[str, int], float] = {}

    for lid in lines:
        r = row_map[lid]
        cycle_min = float(r.round_trip_min)
        hourly_pax = float(r.hourly_pax)
        peak_load = float(r.peak_segment_pax_h)
        max_policy_h = float(r.max_headway_min)

        for m, h in enumerate(headways):
            if h > max_policy_h + 1e-6:
                continue
            if (60.0 / h) * bus_capacity_pax < peak_load:
                continue
            buses = int(math.ceil(cycle_min / h))
            valid_pairs.append((lid, m))
            fleet_req[(lid, m)] = buses
            wait_cost[(lid, m)] = value_of_wait_nzd_h * hourly_pax * (h / 120.0)
            op_cost[(lid, m)] = op_cost_per_bus_h * buses

    if not valid_pairs:
        return FrequencySettingResult(
            status="infeasible_no_valid_headways",
            total_fleet_used=0,
            total_wait_cost_nzd_h=0.0,
            total_op_cost_nzd_h=0.0,
            plans=[],
        )

    model = pyo.ConcreteModel()
    model.L = pyo.Set(initialize=lines)
    model.P = pyo.Set(initialize=valid_pairs, dimen=2)
    model.y = pyo.Var(model.P, domain=pyo.Binary)

    model.obj = pyo.Objective(
        expr=sum((wait_cost[p] + op_cost[p]) * model.y[p] for p in model.P),
        sense=pyo.minimize,
    )
    model.one_headway = pyo.Constraint(
        model.L,
        rule=lambda m, lid: sum(m.y[(ll, idx)] for (ll, idx) in m.P if ll == lid) == 1,
    )
    model.fleet_cap = pyo.Constraint(
        expr=sum(fleet_req[p] * model.y[p] for p in model.P) <= max_fleet_size
    )

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return FrequencySettingResult(
            status=meta.termination,
            total_fleet_used=0,
            total_wait_cost_nzd_h=0.0,
            total_op_cost_nzd_h=0.0,
            plans=[],
        )

    plans: list[LineFrequencyPlan] = []
    tot_fleet = 0
    tot_wait = 0.0
    tot_op = 0.0
    for lid, m in model.P:
        if float(pyo.value(model.y[(lid, m)])) > 0.5:
            h = headways[m]
            buses = fleet_req[(lid, m)]
            tot_fleet += buses
            tot_wait += wait_cost[(lid, m)]
            tot_op += op_cost[(lid, m)]
            plans.append(
                LineFrequencyPlan(
                    line_id=lid,
                    headway_min=h,
                    buses_required=buses,
                    avg_wait_min=round(h / 2.0, 2),
                    hourly_pax=float(row_map[lid].hourly_pax),
                )
            )

    return FrequencySettingResult(
        status=meta.termination,
        total_fleet_used=tot_fleet,
        total_wait_cost_nzd_h=round(tot_wait, 2),
        total_op_cost_nzd_h=round(tot_op, 2),
        plans=plans,
    )
