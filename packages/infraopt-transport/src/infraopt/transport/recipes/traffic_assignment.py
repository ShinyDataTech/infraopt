"""Recipe 2.2: Static traffic assignment (UE & SO), demand sweep, and Braess paradox."""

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


class DemandSweepPoint(BaseModel):
    multiplier: float
    total_trips_vph: float
    ue_vht: float
    so_vht: float
    poa: float
    max_vc_ue: float
    avg_speed_kmh_ue: float


class BraessDemoResult(BaseModel):
    demand_vph: float
    ue_time_without_bridge_min: float
    ue_time_with_bridge_min: float
    so_time_with_bridge_min: float
    paradox_penalty_min: float
    paradox_penalty_pct: float
    bridge_flow_ue_vph: float
    bridge_flow_so_vph: float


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


def run_demand_sensitivity_poa(
    links_df: pd.DataFrame,
    od_df: pd.DataFrame,
    multipliers: tuple[float, ...] = (0.6, 0.8, 1.0, 1.2, 1.4, 1.6),
    alpha: float = 0.15,
    beta: float = 4.0,
) -> list[DemandSweepPoint]:
    """Sweep OD demand scale under UE and SO to measure the Price of Anarchy curve."""
    length_map = {str(r.link_id): float(r.length_km) for r in links_df.itertuples(index=False)}
    points: list[DemandSweepPoint] = []
    for mult in multipliers:
        scaled_od = od_df.copy()
        scaled_od["trips_vph"] = scaled_od["trips_vph"].astype(float) * float(mult)
        tot_trips = float(scaled_od["trips_vph"].sum())
        ue = solve_traffic_assignment(links_df, scaled_od, mode="UE", alpha=alpha, beta=beta)
        so = solve_traffic_assignment(links_df, scaled_od, mode="SO", alpha=alpha, beta=beta)
        poa = ue.total_vht / so.total_vht if so.total_vht > 0 else 1.0
        total_vkt = sum(ue.link_flows_vph[lid] * length_map[lid] for lid in ue.link_flows_vph)
        avg_spd = total_vkt / ue.total_vht if ue.total_vht > 0 else 0.0
        points.append(
            DemandSweepPoint(
                multiplier=round(float(mult), 2),
                total_trips_vph=round(tot_trips, 1),
                ue_vht=ue.total_vht,
                so_vht=so.total_vht,
                poa=round(poa, 4),
                max_vc_ue=ue.max_vc_ratio,
                avg_speed_kmh_ue=round(avg_spd, 2),
            )
        )
    return points


def demo_braess_paradox(demand_vph: float = 4000.0) -> BraessDemoResult:
    """Demonstrate Braess's paradox analytically on the classic 4-node diamond network.

    Linear latency functions: A->B and C->D have t(f) = f / 100 (min);
    A->C and B->D have constant t(f) = 45 (min); shortcut bridge B->C has t(f) = 0 (min).
    """
    d = float(demand_vph)
    # Without bridge: demand splits 50/50 -> each path has t = (d/2)/100 + 45
    t_no_bridge = (d / 2.0) / 100.0 + 45.0

    # With bridge (0-min shortcut B->C):
    # Optimal UE pushes flow x across B->C where (d/2 + x/2)/100 <= 45
    if d <= 4500.0:
        # Under UE, everyone takes A->B->C->D
        x_bridge_ue = d
        t_with_bridge_ue = 2.0 * (d / 100.0)
    else:
        # Interior equilibrium: (d - y)/100 = 45 -> y = d - 4500 on outer edges
        y_outer = (d - 4500.0)
        x_bridge_ue = max(0.0, d - 2.0 * y_outer)
        t_with_bridge_ue = (d - y_outer) / 100.0 + 45.0

    # System optimum never uses the shortcut for d <= 4500
    x_bridge_so = 0.0
    t_with_bridge_so = t_no_bridge

    penalty = t_with_bridge_ue - t_no_bridge
    penalty_pct = (penalty / t_no_bridge) * 100.0 if t_no_bridge > 0 else 0.0

    return BraessDemoResult(
        demand_vph=round(d, 1),
        ue_time_without_bridge_min=round(t_no_bridge, 2),
        ue_time_with_bridge_min=round(t_with_bridge_ue, 2),
        so_time_with_bridge_min=round(t_with_bridge_so, 2),
        paradox_penalty_min=round(penalty, 2),
        paradox_penalty_pct=round(penalty_pct, 2),
        bridge_flow_ue_vph=round(x_bridge_ue, 1),
        bridge_flow_so_vph=round(x_bridge_so, 1),
    )
