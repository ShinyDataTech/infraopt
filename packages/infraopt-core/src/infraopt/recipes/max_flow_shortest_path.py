"""Recipe 5.2: Emergency water max-flow/min-cut resilience and time-expanded transfer LP."""

import networkx as nx
import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class MaxFlowResilienceResult(BaseModel):
    source: str
    sink: str
    max_flow: float
    min_cut_edges: list[str]
    edge_flows: dict[str, float]
    outage_impacts: list[dict[str, float | str]]


def solve_max_flow_min_cut(
    edges_df: pd.DataFrame,
    source: str = "SRC",
    sink: str = "SNK",
) -> MaxFlowResilienceResult:
    """Compute maximum throughput, minimum-cut bottlenecks, and N-1 link outage impacts."""
    G = nx.DiGraph()
    edge_map: dict[tuple[str, str], str] = {}
    for r in edges_df.itertuples(index=False):
        u, v, eid = str(r.from_node), str(r.to_node), str(r.edge_id)
        G.add_edge(u, v, capacity=float(r.capacity), edge_id=eid)
        edge_map[(u, v)] = eid

    max_val, flow_dict = nx.maximum_flow(G, source, sink)
    _, (reachable, non_reachable) = nx.minimum_cut(G, source, sink)

    min_cut_eids = sorted(
        edge_map[(u, v)]
        for u in reachable
        for v in G.successors(u)
        if v in non_reachable
    )

    edge_flows: dict[str, float] = {}
    for (u, v), eid in edge_map.items():
        edge_flows[eid] = round(float(flow_dict.get(u, {}).get(v, 0.0)), 2)

    outage_impacts: list[dict[str, float | str]] = []
    for (u, v), eid in edge_map.items():
        G_mod = G.copy()
        G_mod.remove_edge(u, v)
        new_max = float(nx.maximum_flow_value(G_mod, source, sink))
        loss = max_val - new_max
        outage_impacts.append(
            {
                "edge_id": eid,
                "from_node": u,
                "to_node": v,
                "post_outage_max_flow": round(new_max, 2),
                "capacity_loss": round(loss, 2),
                "pct_loss": round((loss / max_val * 100.0) if max_val > 0 else 0.0, 1),
            }
        )
    outage_impacts.sort(key=lambda d: float(d["capacity_loss"]), reverse=True)

    return MaxFlowResilienceResult(
        source=source,
        sink=sink,
        max_flow=round(float(max_val), 2),
        min_cut_edges=min_cut_eids,
        edge_flows=edge_flows,
        outage_impacts=outage_impacts,
    )


class TimeExpandedFlowResult(BaseModel):
    status: str
    total_cost_dollar: float
    transfer_ml: list[float]
    storage_ml: list[float]
    shortfall_ml: list[float]


def solve_time_expanded_transfer(
    transfers_df: pd.DataFrame,
    initial_storage_ml: float = 40.0,
    max_storage_ml: float = 120.0,
    min_storage_ml: float = 15.0,
    shortfall_penalty_dollar_ml: float = 500.0,
    solver_cfg: SolverConfig | None = None,
) -> TimeExpandedFlowResult:
    """Solve multi-period reservoir transfer as a time-expanded network flow LP."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    df = transfers_df.sort_values("period").reset_index(drop=True)
    T = len(df)

    model = pyo.ConcreteModel()
    model.T = pyo.RangeSet(0, T - 1)
    model.S_idx = pyo.RangeSet(0, T)

    inflow = df["inflow_ml"].astype(float).tolist()
    demand = df["demand_ml"].astype(float).tolist()
    tr_cost = df["transfer_cost_dollar_ml"].astype(float).tolist()
    max_tr = df["max_transfer_ml"].astype(float).tolist()
    hold_cost = df["holding_cost_dollar_ml"].astype(float).tolist()

    model.x = pyo.Var(model.T, domain=pyo.NonNegativeReals, bounds=lambda _, t: (0.0, max_tr[t]))
    model.s = pyo.Var(model.S_idx, domain=pyo.NonNegativeReals, bounds=(min_storage_ml, max_storage_ml))
    model.u = pyo.Var(model.T, domain=pyo.NonNegativeReals)

    model.s_init = pyo.Constraint(expr=model.s[0] == float(initial_storage_ml))
    model.balance = pyo.Constraint(
        model.T,
        rule=lambda m, t: m.s[t + 1] == m.s[t] + inflow[t] - m.x[t],
    )
    model.dem_sat = pyo.Constraint(
        model.T,
        rule=lambda m, t: m.x[t] + m.u[t] >= demand[t],
    )
    model.obj = pyo.Objective(
        expr=sum(
            tr_cost[t] * model.x[t]
            + hold_cost[t] * model.s[t + 1]
            + shortfall_penalty_dollar_ml * model.u[t]
            for t in model.T
        ),
        sense=pyo.minimize,
    )

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return TimeExpandedFlowResult(
            status=meta.termination,
            total_cost_dollar=0.0,
            transfer_ml=[],
            storage_ml=[],
            shortfall_ml=[],
        )

    return TimeExpandedFlowResult(
        status=meta.termination,
        total_cost_dollar=round(float(pyo.value(model.obj)), 2),
        transfer_ml=[round(float(pyo.value(model.x[t])), 2) for t in model.T],
        storage_ml=[round(float(pyo.value(model.s[t])), 2) for t in model.S_idx],
        shortfall_ml=[round(float(pyo.value(model.u[t])), 2) for t in model.T],
    )
