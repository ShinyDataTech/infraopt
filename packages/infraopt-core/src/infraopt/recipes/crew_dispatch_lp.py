"""Recipe 4.2: Multi-quarry aggregate & haul allocation LP with dual & reduced-cost extraction."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class QuarryDispatchResult(BaseModel):
    status: str
    total_cost_dollar: float
    total_carbon_kg: float
    shipments: list[dict[str, float | str]]
    quarry_shadow_prices_dollar_t: dict[str, float]
    site_marginal_costs_dollar_t: dict[str, float]
    unused_route_reduced_costs_dollar_t: dict[str, float]


def solve_quarry_dispatch(
    quarries_df: pd.DataFrame,
    demands_df: pd.DataFrame,
    haul_costs_df: pd.DataFrame,
    solver_cfg: SolverConfig | None = None,
) -> QuarryDispatchResult:
    """Minimize extraction + haul cost across quarries and sites while extracting dual insights."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    model = pyo.ConcreteModel()
    model.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    model.rc = pyo.Suffix(direction=pyo.Suffix.IMPORT)

    q_df = quarries_df.copy()
    q_df["quarry_id"] = q_df["quarry_id"].astype(str)
    q_df = q_df.set_index("quarry_id")

    s_df = demands_df.copy()
    s_df["site_id"] = s_df["site_id"].astype(str)
    s_df = s_df.set_index("site_id")

    quarries = q_df.index.tolist()
    sites = s_df.index.tolist()

    model.Q = pyo.Set(initialize=quarries)
    model.S = pyo.Set(initialize=sites)

    cap = q_df["capacity_t"].astype(float).to_dict()
    ext_cost = q_df["unit_extraction_cost_dollar_t"].astype(float).to_dict()
    ext_carbon = q_df["carbon_kg_t"].astype(float).to_dict()
    demand = s_df["demand_t"].astype(float).to_dict()
    haul_cost = {
        (str(r.quarry_id), str(r.site_id)): float(r.haul_cost_dollar_t)
        for r in haul_costs_df.itertuples(index=False)
    }

    model.x = pyo.Var(model.Q, model.S, domain=pyo.NonNegativeReals)
    model.obj = pyo.Objective(
        expr=sum(
            (ext_cost[q] + haul_cost[(q, s)]) * model.x[q, s]
            for q in model.Q
            for s in model.S
        ),
        sense=pyo.minimize,
    )
    model.supply = pyo.Constraint(
        model.Q, rule=lambda m, q: sum(m.x[q, s] for s in m.S) <= cap[q]
    )
    model.demand_met = pyo.Constraint(
        model.S, rule=lambda m, s: sum(m.x[q, s] for q in m.Q) == demand[s]
    )

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return QuarryDispatchResult(
            status=meta.termination,
            total_cost_dollar=0.0,
            total_carbon_kg=0.0,
            shipments=[],
            quarry_shadow_prices_dollar_t={},
            site_marginal_costs_dollar_t={},
            unused_route_reduced_costs_dollar_t={},
        )

    shipments: list[dict[str, float | str]] = []
    unused_rc: dict[str, float] = {}
    total_carbon = 0.0
    for q in model.Q:
        for s in model.S:
            qty = float(pyo.value(model.x[q, s]))
            unit_tot = ext_cost[q] + haul_cost[(q, s)]
            if qty > 1e-4:
                shipments.append(
                    {
                        "quarry_id": q,
                        "site_id": s,
                        "tonnes": round(qty, 2),
                        "delivered_unit_cost": round(unit_tot, 2),
                        "route_cost_dollar": round(qty * unit_tot, 2),
                    }
                )
                total_carbon += qty * ext_carbon[q]
            else:
                rc_val = float(model.rc[model.x[q, s]]) if model.x[q, s] in model.rc else 0.0
                unused_rc[f"{q}->{s}"] = round(rc_val, 2)

    q_duals = {
        q: round(float(model.dual[model.supply[q]]), 2) if model.supply[q] in model.dual else 0.0
        for q in model.Q
    }
    s_duals = {
        s: round(float(model.dual[model.demand_met[s]]), 2) if model.demand_met[s] in model.dual else 0.0
        for s in model.S
    }

    return QuarryDispatchResult(
        status=meta.termination,
        total_cost_dollar=round(float(pyo.value(model.obj)), 2),
        total_carbon_kg=round(total_carbon, 1),
        shipments=shipments,
        quarry_shadow_prices_dollar_t=q_duals,
        site_marginal_costs_dollar_t=s_duals,
        unused_route_reduced_costs_dollar_t=unused_rc,
    )
