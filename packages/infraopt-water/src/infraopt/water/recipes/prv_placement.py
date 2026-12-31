"""Recipe 3.3: Pressure-Reducing Valve (PRV) siting and head-drop set-point MILP."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class PRVPlacementResult(BaseModel):
    status: str
    prvs_installed: list[str]
    prv_setpoints_drop_m: dict[str, float]
    avg_pressure_before_m: float
    avg_pressure_after_m: float
    annual_prv_capex_nzd: float
    annual_leak_cost_after_nzd: float


def solve_prv_placement(
    zones_df: pd.DataFrame,
    prvs_df: pd.DataFrame,
    upstream_map: dict[str, list[str]],
    max_prvs: int = 5,
    solver_cfg: SolverConfig | None = None,
) -> PRVPlacementResult:
    """Select optimal PRV sites and head-drop set-points to minimize leakage + CapEx."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    zones = zones_df["zone_id"].astype(str).tolist()
    prvs = prvs_df["prv_id"].astype(str).tolist()
    z_map = {str(r.zone_id): r for r in zones_df.itertuples(index=False)}
    p_map = {str(r.prv_id): r for r in prvs_df.itertuples(index=False)}

    model = pyo.ConcreteModel()
    model.Z = pyo.Set(initialize=zones)
    model.E = pyo.Set(initialize=prvs)
    model.y = pyo.Var(model.E, domain=pyo.Binary)
    model.dh = pyo.Var(model.E, domain=pyo.NonNegativeReals)
    model.p = pyo.Var(model.Z, domain=pyo.NonNegativeReals)

    model.obj = pyo.Objective(
        expr=sum(float(p_map[e].annual_capex_nzd) * model.y[e] for e in model.E)
        + sum(float(z_map[z].leak_cost_per_m_yr_nzd) * model.p[z] for z in model.Z),
        sense=pyo.minimize,
    )
    model.pressure_link = pyo.Constraint(
        model.Z,
        rule=lambda m, z: m.p[z]
        == float(z_map[z].base_pressure_m)
        - sum(m.dh[e] for e in upstream_map.get(z, []) if e in p_map),
    )
    model.min_press = pyo.Constraint(
        model.Z, rule=lambda m, z: m.p[z] >= float(z_map[z].min_pressure_m)
    )
    model.dh_cap = pyo.Constraint(
        model.E, rule=lambda m, e: m.dh[e] <= float(p_map[e].max_drop_m) * m.y[e]
    )
    model.prv_budget = pyo.Constraint(expr=sum(model.y[e] for e in model.E) <= max_prvs)

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return PRVPlacementResult(
            status=meta.termination,
            prvs_installed=[],
            prv_setpoints_drop_m={},
            avg_pressure_before_m=0.0,
            avg_pressure_after_m=0.0,
            annual_prv_capex_nzd=0.0,
            annual_leak_cost_after_nzd=0.0,
        )

    installed = [e for e in model.E if float(pyo.value(model.y[e])) > 0.5]
    drops = {e: round(float(pyo.value(model.dh[e])), 2) for e in installed}
    capex = sum(float(p_map[e].annual_capex_nzd) for e in installed)
    leak_after = sum(
        float(z_map[z].leak_cost_per_m_yr_nzd) * float(pyo.value(model.p[z])) for z in model.Z
    )
    avg_before = sum(float(z_map[z].base_pressure_m) for z in zones) / len(zones)
    avg_after = sum(float(pyo.value(model.p[z])) for z in zones) / len(zones)

    return PRVPlacementResult(
        status=meta.termination,
        prvs_installed=installed,
        prv_setpoints_drop_m=drops,
        avg_pressure_before_m=round(avg_before, 2),
        avg_pressure_after_m=round(avg_after, 2),
        annual_prv_capex_nzd=round(capex, 2),
        annual_leak_cost_after_nzd=round(leak_after, 2),
    )
