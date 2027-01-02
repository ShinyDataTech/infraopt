"""Recipe 2.1: Road graph construction, OD connectivity audit, dual turn graph, and gravity OD."""

import networkx as nx
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class ODSkimReport(BaseModel):
    link_count: int
    od_pairs_checked: int
    total_trips_vph: float
    unreachable_pairs: list[tuple[str, str]]
    free_flow_vht: float = Field(description="Baseline free-flow Vehicle-Hours Traveled")
    skim_df_records: list[dict[str, float | str]]


class DualPathResult(BaseModel):
    origin: str
    destination: str
    primal_path_nodes: list[str]
    primal_time_min: float
    dual_path_links: list[str]
    dual_path_nodes: list[str]
    dual_time_min: float
    turn_penalty_added_min: float
    route_changed: bool
    banned_turns_count: int


class GravityODResult(BaseModel):
    zones: list[str]
    beta: float
    iterations: int
    max_balance_error: float
    total_trips_vph: float
    od_matrix: list[list[float]]
    od_records: list[dict[str, float | str]]


def build_road_graph(links_df: pd.DataFrame) -> nx.DiGraph:
    """Build a directed road graph with free-flow travel time (min) on every link."""
    graph = nx.DiGraph()
    for r in links_df.itertuples(index=False):
        speed = float(r.free_speed_kmh)
        if speed <= 0.0:
            raise ValueError(f"Link {r.link_id} has non-positive free_speed_kmh ({speed}).")
        t0_min = (float(r.length_km) / speed) * 60.0
        graph.add_edge(
            str(r.from_node),
            str(r.to_node),
            link_id=str(r.link_id),
            length_km=float(r.length_km),
            t0_min=t0_min,
            capacity_vph=float(r.capacity_vph),
        )
    return graph


def validate_and_skim_od(
    links_df: pd.DataFrame,
    od_df: pd.DataFrame,
) -> ODSkimReport:
    """Validate OD connectivity against the road graph and compute free-flow travel-time skims."""
    graph = build_road_graph(links_df)
    unreachable: list[tuple[str, str]] = []
    records: list[dict[str, float | str]] = []
    total_trips = 0.0
    total_vht = 0.0

    for row in od_df.itertuples(index=False):
        o = str(row.origin)
        d = str(row.destination)
        trips = float(row.trips_vph)
        if trips < 0.0:
            raise ValueError(f"Negative trip count ({trips}) for OD pair ({o}, {d}).")

        total_trips += trips
        if o == d:
            records.append({"origin": o, "destination": d, "trips_vph": trips, "t0_min": 0.0})
            continue

        try:
            t0_min = float(nx.shortest_path_length(graph, source=o, target=d, weight="t0_min"))
            total_vht += trips * (t0_min / 60.0)
            records.append(
                {
                    "origin": o,
                    "destination": d,
                    "trips_vph": trips,
                    "t0_min": round(t0_min, 3),
                }
            )
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            unreachable.append((o, d))

    return ODSkimReport(
        link_count=graph.number_of_edges(),
        od_pairs_checked=len(od_df),
        total_trips_vph=round(total_trips, 2),
        unreachable_pairs=unreachable,
        free_flow_vht=round(total_vht, 2),
        skim_df_records=records,
    )


def solve_turn_penalty_dual_graph(
    links_df: pd.DataFrame,
    turns_df: pd.DataFrame,
    origin: str,
    destination: str,
    default_turn_penalty_min: float = 0.25,
) -> DualPathResult:
    """Compare primal shortest path vs. dual (line-graph) path with turn penalties & bans."""
    primal = build_road_graph(links_df)
    primal_nodes = nx.shortest_path(primal, source=origin, target=destination, weight="t0_min")
    primal_time = float(
        nx.shortest_path_length(primal, source=origin, target=destination, weight="t0_min")
    )

    link_meta: dict[str, dict[str, float | str]] = {}
    for r in links_df.itertuples(index=False):
        lid = str(r.link_id)
        t0_min = (float(r.length_km) / float(r.free_speed_kmh)) * 60.0
        link_meta[lid] = {
            "from_node": str(r.from_node),
            "to_node": str(r.to_node),
            "t0_min": t0_min,
        }

    turn_rules: dict[tuple[str, str], tuple[float, bool]] = {}
    banned_count = 0
    for r in turns_df.itertuples(index=False):
        allowed_val = r.allowed
        if isinstance(allowed_val, str):
            allowed = allowed_val.strip().lower() not in {"false", "0", "no"}
        else:
            allowed = bool(allowed_val)
        if not allowed:
            banned_count += 1
        turn_rules[(str(r.in_link_id), str(r.out_link_id))] = (float(r.penalty_min), allowed)

    dual = nx.DiGraph()
    src_super = "__ORIGIN__"
    dst_super = "__DEST__"
    dual.add_node(src_super)
    dual.add_node(dst_super)

    for lid, info in link_meta.items():
        dual.add_node(lid, t0_min=info["t0_min"])
        if info["from_node"] == origin:
            dual.add_edge(src_super, lid, weight=float(info["t0_min"]))
        if info["to_node"] == destination:
            dual.add_edge(lid, dst_super, weight=0.0)

    for l_in, in_info in link_meta.items():
        for l_out, out_info in link_meta.items():
            if in_info["to_node"] != out_info["from_node"]:
                continue
            # Treat exact reversal as U-turn banned unless explicitly allowed
            is_u_turn = in_info["from_node"] == out_info["to_node"]
            if (l_in, l_out) in turn_rules:
                penalty, allowed = turn_rules[(l_in, l_out)]
                if not allowed:
                    continue
            elif is_u_turn:
                continue
            else:
                penalty = default_turn_penalty_min
            dual.add_edge(l_in, l_out, weight=penalty + float(out_info["t0_min"]))

    dual_raw = nx.shortest_path(dual, source=src_super, target=dst_super, weight="weight")
    dual_time = float(
        nx.shortest_path_length(dual, source=src_super, target=dst_super, weight="weight")
    )
    dual_links = [n for n in dual_raw if n not in {src_super, dst_super}]
    dual_nodes = [str(link_meta[dual_links[0]]["from_node"])] + [
        str(link_meta[lid]["to_node"]) for lid in dual_links
    ]

    return DualPathResult(
        origin=origin,
        destination=destination,
        primal_path_nodes=[str(n) for n in primal_nodes],
        primal_time_min=round(primal_time, 3),
        dual_path_links=dual_links,
        dual_path_nodes=dual_nodes,
        dual_time_min=round(dual_time, 3),
        turn_penalty_added_min=round(dual_time - primal_time, 3),
        route_changed=([str(n) for n in primal_nodes] != dual_nodes),
        banned_turns_count=banned_count,
    )


def estimate_gravity_od_matrix(
    zones: list[str],
    productions: list[float],
    attractions: list[float],
    impedance_min: list[list[float]],
    beta: float = 0.08,
    max_iter: int = 80,
    tol: float = 1e-4,
) -> GravityODResult:
    """Doubly-constrained Furness/gravity trip distribution balancing O_i and D_j."""
    n = len(zones)
    o_vec = np.asarray(productions, dtype=float)
    d_vec = np.asarray(attractions, dtype=float)
    if abs(o_vec.sum() - d_vec.sum()) > 1e-6 and d_vec.sum() > 0:
        d_vec = d_vec * (o_vec.sum() / d_vec.sum())
    c_mat = np.asarray(impedance_min, dtype=float)
    friction = np.exp(-beta * c_mat)
    np.fill_diagonal(friction, 0.0)

    a_factor = np.ones(n, dtype=float)
    b_factor = np.ones(n, dtype=float)
    iters = 0
    max_err = 0.0
    t_mat = np.zeros((n, n), dtype=float)

    for k in range(1, max_iter + 1):
        iters = k
        denom_a = friction @ (b_factor * d_vec)
        a_factor = np.where(denom_a > 1e-12, 1.0 / denom_a, 0.0)
        denom_b = friction.T @ (a_factor * o_vec)
        b_factor = np.where(denom_b > 1e-12, 1.0 / denom_b, 0.0)
        t_mat = (a_factor[:, None] * o_vec[:, None]) * friction * (b_factor[None, :] * d_vec[None, :])
        row_err = float(np.max(np.abs(t_mat.sum(axis=1) - o_vec)))
        col_err = float(np.max(np.abs(t_mat.sum(axis=0) - d_vec)))
        max_err = max(row_err, col_err)
        if max_err < tol:
            break

    records: list[dict[str, float | str]] = []
    for i, oz in enumerate(zones):
        for j, dz in enumerate(zones):
            if i != j and t_mat[i, j] > 0.01:
                records.append(
                    {
                        "origin": oz,
                        "destination": dz,
                        "trips_vph": round(float(t_mat[i, j]), 2),
                        "impedance_min": round(float(c_mat[i, j]), 2),
                    }
                )

    return GravityODResult(
        zones=list(zones),
        beta=beta,
        iterations=iters,
        max_balance_error=round(max_err, 6),
        total_trips_vph=round(float(t_mat.sum()), 2),
        od_matrix=[[round(float(v), 2) for v in row] for row in t_mat],
        od_records=records,
    )
