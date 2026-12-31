"""Recipe 2.2: Static traffic assignment (User Equilibrium & System Optimum) via Frank-Wolfe."""

import networkx as nx
import pandas as pd
from pydantic import BaseModel
from scipy.optimize import minimize_scalar

from infraopt.transport.recipes.od_skim import build_road_graph


class AssignmentResult(BaseModel):
    mode: str
    iterations: int
    total_vht: float
    max_vc_ratio: float
    link_flows_vph: dict[str, float]
    link_vc_ratios: dict[str, float]


def _bpr_time(flow: float, t0: float, cap: float, alpha: float = 0.15, beta: float = 4.0) -> float:
    return t0 * (1.0 + alpha * ((max(flow, 0.0) / cap) ** beta))


def _bpr_integral(
    flow: float, t0: float, cap: float, alpha: float = 0.15, beta: float = 4.0
) -> float:
    return t0 * (flow + (alpha / (beta + 1.0)) * cap * ((max(flow, 0.0) / cap) ** (beta + 1.0)))


def _bpr_marginal_time(
    flow: float, t0: float, cap: float, alpha: float = 0.15, beta: float = 4.0
) -> float:
    return t0 * (1.0 + alpha * (beta + 1.0) * ((max(flow, 0.0) / cap) ** beta))


def _all_or_nothing(
    graph: nx.DiGraph, od_df: pd.DataFrame, weight_attr: str
) -> dict[tuple[str, str], float]:
    loads: dict[tuple[str, str], float] = {e: 0.0 for e in graph.edges()}
    for row in od_df.itertuples(index=False):
        o, d, trips = str(row.origin), str(row.destination), float(row.trips_vph)
        if o == d or trips <= 0.0:
            continue
        path = nx.shortest_path(graph, source=o, target=d, weight=weight_attr)
        for u, v in zip(path[:-1], path[1:], strict=True):
            loads[(u, v)] += trips
    return loads


def solve_traffic_assignment(
    links_df: pd.DataFrame,
    od_df: pd.DataFrame,
    mode: str = "UE",
    alpha: float = 0.15,
    beta: float = 4.0,
    max_iter: int = 40,
    tol: float = 1e-4,
) -> AssignmentResult:
    """Solve static traffic assignment for User Equilibrium ('UE') or System Optimum ('SO')."""
    if mode not in {"UE", "SO"}:
        raise ValueError("mode must be 'UE' or 'SO'")

    graph = build_road_graph(links_df)
    edges = list(graph.edges())
    x = _all_or_nothing(graph, od_df, weight_attr="t0_min")

    iters_run = 0
    for k in range(1, max_iter + 1):
        iters_run = k
        for u, v in edges:
            d = graph[u][v]
            if mode == "UE":
                d["weight"] = _bpr_time(x[(u, v)], d["t0_min"], d["capacity_vph"], alpha, beta)
            else:
                d["weight"] = _bpr_marginal_time(
                    x[(u, v)], d["t0_min"], d["capacity_vph"], alpha, beta
                )

        y = _all_or_nothing(graph, od_df, weight_attr="weight")

        def line_obj(step: float, x_cur=x, y_dir=y) -> float:
            total = 0.0
            for u, v in edges:
                f = (1.0 - step) * x_cur[(u, v)] + step * y_dir[(u, v)]
                d = graph[u][v]
                if mode == "UE":
                    total += _bpr_integral(f, d["t0_min"], d["capacity_vph"], alpha, beta)
                else:
                    total += f * _bpr_time(f, d["t0_min"], d["capacity_vph"], alpha, beta)
            return total

        res = minimize_scalar(line_obj, bounds=(0.0, 1.0), method="bounded")
        step = float(res.x)

        max_delta = 0.0
        for e in edges:
            new_val = (1.0 - step) * x[e] + step * y[e]
            max_delta = max(max_delta, abs(new_val - x[e]))
            x[e] = new_val
        if max_delta < tol:
            break

    total_vht = 0.0
    link_flows: dict[str, float] = {}
    link_vc: dict[str, float] = {}
    max_vc = 0.0
    for u, v in edges:
        d = graph[u][v]
        f = x[(u, v)]
        t_min = _bpr_time(f, d["t0_min"], d["capacity_vph"], alpha, beta)
        vc = f / d["capacity_vph"]
        total_vht += f * (t_min / 60.0)
        link_flows[d["link_id"]] = round(f, 2)
        link_vc[d["link_id"]] = round(vc, 3)
        max_vc = max(max_vc, vc)

    return AssignmentResult(
        mode=mode,
        iterations=iters_run,
        total_vht=round(total_vht, 2),
        max_vc_ratio=round(max_vc, 3),
        link_flows_vph=link_flows,
        link_vc_ratios=link_vc,
    )
