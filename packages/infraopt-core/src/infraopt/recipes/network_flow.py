"""Recipe 5.1: Minimum-cost directed network flow with congestion alerts."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class MinCostFlowResult(BaseModel):
    status: str
    total_cost: float
    edge_flows: dict[str, float]
    congested_edges: list[str]
    max_utilization_pct: float


def solve_min_cost_flow(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    utilization_alert: float = 0.95,
    solver_cfg: SolverConfig | None = None,
) -> MinCostFlowResult:
    """Solve single-commodity minimum-cost flow and flag arcs exceeding utilization_alert."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    model = pyo.ConcreteModel()

    nodes = nodes_df["node_id"].astype(str).tolist()
    edges = [
        (str(r.from_node), str(r.to_node), str(r.edge_id))
        for r in edges_df.itertuples(index=False)
    ]

    model.V = pyo.Set(initialize=nodes)
    model.E = pyo.Set(initialize=edges, dimen=3)

    # Convention: negative demand = supply; net outflow b_i = -demand_i
    supply = {str(r.node_id): -float(r.demand) for r in nodes_df.itertuples(index=False)}
    cap = {
        (str(r.from_node), str(r.to_node), str(r.edge_id)): float(r.capacity)
        for r in edges_df.itertuples(index=False)
    }
    cost = {
        (str(r.from_node), str(r.to_node), str(r.edge_id)): float(r.unit_cost)
        for r in edges_df.itertuples(index=False)
    }

    model.f = pyo.Var(
        model.E,
        domain=pyo.NonNegativeReals,
        bounds=lambda _, u, v, eid: (0.0, cap[(u, v, eid)]),
    )
    model.obj = pyo.Objective(
        expr=sum(cost[e] * model.f[e] for e in model.E), sense=pyo.minimize
    )

    def balance_rule(m, node):
        outflow = sum(m.f[(u, v, eid)] for (u, v, eid) in m.E if u == node)
        inflow = sum(m.f[(u, v, eid)] for (u, v, eid) in m.E if v == node)
        return outflow - inflow == supply[node]

    model.balance = pyo.Constraint(model.V, rule=balance_rule)

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return MinCostFlowResult(
            status=meta.termination,
            total_cost=0.0,
            edge_flows={},
            congested_edges=[],
            max_utilization_pct=0.0,
        )

    edge_flows: dict[str, float] = {}
    congested: list[str] = []
    max_util = 0.0
    for u, v, eid in model.E:
        val = float(pyo.value(model.f[(u, v, eid)]))
        c = cap[(u, v, eid)]
        edge_flows[eid] = round(val, 3)
        if c > 0.0:
            util = val / c
            max_util = max(max_util, util)
            if util >= utilization_alert:
                congested.append(eid)

    return MinCostFlowResult(
        status=meta.termination,
        total_cost=round(float(pyo.value(model.obj)), 2),
        edge_flows=edge_flows,
        congested_edges=congested,
        max_utilization_pct=round(max_util * 100.0, 1),
    )
