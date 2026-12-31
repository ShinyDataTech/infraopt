"""Recipe 6.1: Fixed-charge capacitated facility location MILP with disaggregate cuts."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class FacilityLocationResult(BaseModel):
    status: str
    total_cost: float
    fixed_cost: float
    transport_cost: float
    opened_facilities: list[str]
    allocations: list[dict[str, float | str]]


def solve_facility_location(
    facilities_df: pd.DataFrame,
    demands_df: pd.DataFrame,
    cost_matrix_df: pd.DataFrame,
    use_tight_cuts: bool = True,
    solver_cfg: SolverConfig | None = None,
) -> FacilityLocationResult:
    """Solve capacitated facility siting with optional tight disaggregate linking cuts."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=30.0, mip_rel_gap=0.01)
    model = pyo.ConcreteModel()

    fac_idx = facilities_df.copy()
    fac_idx["facility_id"] = fac_idx["facility_id"].astype(str)
    fac_idx = fac_idx.set_index("facility_id")

    dem_idx = demands_df.copy()
    dem_idx["zone_id"] = dem_idx["zone_id"].astype(str)
    dem_idx = dem_idx.set_index("zone_id")

    facs = fac_idx.index.tolist()
    zones = dem_idx.index.tolist()

    model.I = pyo.Set(initialize=facs)
    model.J = pyo.Set(initialize=zones)

    fixed_cost = fac_idx["fixed_cost"].astype(float).to_dict()
    capacity = fac_idx["capacity"].astype(float).to_dict()
    demand = dem_idx["demand"].astype(float).to_dict()
    unit_cost = {
        (str(r.facility_id), str(r.zone_id)): float(r.unit_cost)
        for r in cost_matrix_df.itertuples(index=False)
    }

    model.y = pyo.Var(model.I, domain=pyo.Binary)
    model.x = pyo.Var(model.I, model.J, domain=pyo.NonNegativeReals)

    model.obj = pyo.Objective(
        expr=sum(fixed_cost[i] * model.y[i] for i in model.I)
        + sum(unit_cost[(i, j)] * model.x[i, j] for i in model.I for j in model.J),
        sense=pyo.minimize,
    )
    model.demand_sat = pyo.Constraint(
        model.J, rule=lambda m, j: sum(m.x[i, j] for i in m.I) == demand[j]
    )
    model.fac_cap = pyo.Constraint(
        model.I, rule=lambda m, i: sum(m.x[i, j] for j in m.J) <= capacity[i] * m.y[i]
    )
    if use_tight_cuts:
        model.tight_cut = pyo.Constraint(
            model.I,
            model.J,
            rule=lambda m, i, j: m.x[i, j] <= min(demand[j], capacity[i]) * m.y[i],
        )

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return FacilityLocationResult(
            status=meta.termination,
            total_cost=0.0,
            fixed_cost=0.0,
            transport_cost=0.0,
            opened_facilities=[],
            allocations=[],
        )

    opened = [i for i in model.I if float(pyo.value(model.y[i])) > 0.5]
    f_cost = sum(fixed_cost[i] for i in opened)
    t_cost = sum(
        unit_cost[(i, j)] * float(pyo.value(model.x[i, j]))
        for i in model.I
        for j in model.J
    )
    allocs = [
        {
            "facility_id": i,
            "zone_id": j,
            "flow": round(float(pyo.value(model.x[i, j])), 3),
        }
        for i in model.I
        for j in model.J
        if float(pyo.value(model.x[i, j])) > 1e-4
    ]

    return FacilityLocationResult(
        status=meta.termination,
        total_cost=round(f_cost + t_cost, 2),
        fixed_cost=round(f_cost, 2),
        transport_cost=round(t_cost, 2),
        opened_facilities=opened,
        allocations=allocs,
    )
