"""Recipe 3.3: Pressure-Reducing Valve (PRV) siting, FAVAD leakage, and budget sweep MILP."""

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
    annual_prv_capex_dollar: float
    annual_leak_cost_after_dollar: float


class PRVBudgetPoint(BaseModel):
    max_prvs: int
    status: str
    prvs_installed: list[str]
    avg_pressure_after_m: float
    annual_prv_capex_dollar: float
    annual_leak_cost_after_dollar: float
    favad_leak_cost_after_dollar: float
    annual_net_savings_dollar: float
    payback_years_proxy: float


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
        expr=sum(float(p_map[e].annual_capex_dollar) * model.y[e] for e in model.E)
        + sum(float(z_map[z].leak_cost_per_m_yr_dollar) * model.p[z] for z in model.Z),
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
            annual_prv_capex_dollar=0.0,
            annual_leak_cost_after_dollar=0.0,
        )

    installed = [e for e in model.E if float(pyo.value(model.y[e])) > 0.5]
    drops = {e: round(float(pyo.value(model.dh[e])), 2) for e in installed}
    capex = sum(float(p_map[e].annual_capex_dollar) for e in installed)
    leak_after = sum(
        float(z_map[z].leak_cost_per_m_yr_dollar) * float(pyo.value(model.p[z])) for z in model.Z
    )
    avg_before = sum(float(z_map[z].base_pressure_m) for z in zones) / len(zones)
    avg_after = sum(float(pyo.value(model.p[z])) for z in zones) / len(zones)

    return PRVPlacementResult(
        status=meta.termination,
        prvs_installed=installed,
        prv_setpoints_drop_m=drops,
        avg_pressure_before_m=round(avg_before, 2),
        avg_pressure_after_m=round(avg_after, 2),
        annual_prv_capex_dollar=round(capex, 2),
        annual_leak_cost_after_dollar=round(leak_after, 2),
    )


def sweep_prv_leakage_curve(
    zones_df: pd.DataFrame,
    prvs_df: pd.DataFrame,
    upstream_map: dict[str, list[str]],
    max_prvs_list: tuple[int, ...] = (0, 1, 2, 3, 4, 5),
    n1_exponent: float = 1.15,
    solver_cfg: SolverConfig | None = None,
) -> list[PRVBudgetPoint]:
    """Sweep PRV count caps and compare linear MILP leakage cost vs. nonlinear FAVAD power law."""
    base_leak = sum(
        float(r.leak_cost_per_m_yr_dollar) * float(r.base_pressure_m)
        for r in zones_df.itertuples(index=False)
    )
    out: list[PRVBudgetPoint] = []
    for k in max_prvs_list:
        res = solve_prv_placement(zones_df, prvs_df, upstream_map, max_prvs=int(k), solver_cfg=solver_cfg)
        if res.status.lower() not in {"optimal", "feasible"}:
            continue
        # Evaluate nonlinear FAVAD power law L = L0 * (P / P0)^N1 for each zone
        favad_after = 0.0
        for r in zones_df.itertuples(index=False):
            z = str(r.zone_id)
            p0 = float(r.base_pressure_m)
            drop = sum(res.prv_setpoints_drop_m.get(e, 0.0) for e in upstream_map.get(z, []))
            p_new = max(float(r.min_pressure_m), p0 - drop)
            l0 = float(r.leak_cost_per_m_yr_dollar) * p0
            favad_after += l0 * ((p_new / p0) ** n1_exponent) if p0 > 0 else 0.0

        gross_save = base_leak - res.annual_leak_cost_after_dollar
        net_save = gross_save - res.annual_prv_capex_dollar
        payback = (res.annual_prv_capex_dollar / gross_save) if gross_save > 0 else 0.0
        out.append(
            PRVBudgetPoint(
                max_prvs=int(k),
                status=res.status,
                prvs_installed=res.prvs_installed,
                avg_pressure_after_m=res.avg_pressure_after_m,
                annual_prv_capex_dollar=res.annual_prv_capex_dollar,
                annual_leak_cost_after_dollar=res.annual_leak_cost_after_dollar,
                favad_leak_cost_after_dollar=round(favad_after, 2),
                annual_net_savings_dollar=round(net_save, 2),
                payback_years_proxy=round(payback, 3),
            )
        )
    return out
