"""Recipe 3.1: Water distribution network connectivity, source, dead-end, and elevation audit."""

import networkx as nx
import pandas as pd
from pydantic import BaseModel


class WaterAuditReport(BaseModel):
    node_count: int
    open_pipe_count: int
    source_count: int
    total_demand_ls: float
    min_elevation_m: float
    max_elevation_m: float
    isolated_demand_nodes: list[str]
    dead_end_nodes: list[str]
    elevation_outliers: list[str]
    passed: bool
    issues: list[str]


def audit_water_network(
    junctions_df: pd.DataFrame,
    pipes_df: pd.DataFrame,
    max_elevation_jump_m: float = 80.0,
) -> tuple[nx.Graph, WaterAuditReport]:
    """Audit connectivity, water sources, dead ends, and elevation jumps before optimization."""
    issues: list[str] = []
    known_nodes = set(junctions_df["node_id"].astype(str))
    sources = {
        str(r.node_id)
        for r in junctions_df.itertuples(index=False)
        if str(r.node_type).lower() in {"tank", "reservoir"}
    }
    if not sources:
        issues.append("No water source (tank or reservoir) found in junctions_df.")

    graph = nx.Graph()
    elev_map: dict[str, float] = {}
    demand_map: dict[str, float] = {}
    for r in junctions_df.itertuples(index=False):
        nid = str(r.node_id)
        elev = float(r.elevation_m)
        dem_m3s = float(r.base_demand_m3s)
        elev_map[nid] = elev
        demand_map[nid] = dem_m3s
        graph.add_node(nid, node_type=str(r.node_type).lower(), elevation_m=elev, demand_m3s=dem_m3s)

    open_pipes = 0
    elev_outliers: list[str] = []
    for r in pipes_df.itertuples(index=False):
        u, v = str(r.from_node), str(r.to_node)
        if str(r.status).lower() != "open":
            continue
        if u not in known_nodes or v not in known_nodes:
            issues.append(f"Pipe {r.pipe_id} references unknown node(s): ({u}, {v}).")
            continue
        open_pipes += 1
        graph.add_edge(
            u,
            v,
            pipe_id=str(r.pipe_id),
            length_m=float(r.length_m),
            diameter_m=float(r.diameter_m),
            hazen_c=float(r.hazen_c),
        )
        if abs(elev_map[u] - elev_map[v]) > max_elevation_jump_m:
            elev_outliers.append(str(r.pipe_id))

    if elev_outliers:
        issues.append(
            f"{len(elev_outliers)} pipe(s) exceed {max_elevation_jump_m} m elevation jump (check datum)."
        )

    isolated_demand: list[str] = []
    for comp in nx.connected_components(graph):
        if len(comp.intersection(sources)) == 0:
            for nid in comp:
                if demand_map.get(nid, 0.0) > 0.0:
                    isolated_demand.append(nid)

    if isolated_demand:
        issues.append(
            f"{len(isolated_demand)} demand node(s) are disconnected from any water source."
        )

    dead_ends = [
        nid
        for nid, deg in graph.degree()
        if deg == 1 and str(graph.nodes[nid]["node_type"]) == "junction"
    ]
    elev_vals = list(elev_map.values()) if elev_map else [0.0]

    report = WaterAuditReport(
        node_count=graph.number_of_nodes(),
        open_pipe_count=open_pipes,
        source_count=len(sources),
        total_demand_ls=round(sum(demand_map.values()) * 1000.0, 2),
        min_elevation_m=round(min(elev_vals), 2),
        max_elevation_m=round(max(elev_vals), 2),
        isolated_demand_nodes=sorted(isolated_demand),
        dead_end_nodes=sorted(dead_ends),
        elevation_outliers=sorted(elev_outliers),
        passed=len(issues) == 0,
        issues=issues,
    )
    return graph, report
