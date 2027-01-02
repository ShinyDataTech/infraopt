"""Recipe 3.1: Water distribution network audit and hydraulic grade line (HGL) profile."""

import math
from collections import deque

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


class ElevationProfileItem(BaseModel):
    node_id: str
    zone_name: str
    elevation_m: float
    hgl_m: float
    head_loss_from_source_m: float
    pressure_m: float
    low_pressure_flag: bool


class PipeHydraulicItem(BaseModel):
    pipe_id: str
    from_node: str
    to_node: str
    flow_m3s: float
    diameter_m: float
    velocity_ms: float
    head_loss_m: float
    high_velocity_flag: bool


class HydraulicProfileReport(BaseModel):
    source_id: str
    source_head_m: float
    min_pressure_m: float
    max_pressure_m: float
    max_velocity_ms: float
    total_head_loss_m: float
    low_pressure_nodes: list[str]
    high_velocity_pipes: list[str]
    nodes: list[ElevationProfileItem]
    pipes: list[PipeHydraulicItem]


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


def compute_hydraulic_profile(
    junctions_df: pd.DataFrame,
    pipes_df: pd.DataFrame,
    min_pressure_threshold_m: float = 25.0,
    max_velocity_threshold_ms: float = 2.5,
) -> HydraulicProfileReport:
    """Compute Hazen-Williams pipe velocities, head losses, and BFS nodal HGL/pressure profile."""
    j_map = {str(r.node_id): r for r in junctions_df.itertuples(index=False)}
    sources = [
        str(r.node_id)
        for r in junctions_df.itertuples(index=False)
        if str(r.node_type).lower() in {"tank", "reservoir"}
    ]
    if not sources:
        raise ValueError("No reservoir or tank source node found in junctions_df.")
    src = sources[0]
    src_head = float(j_map[src].elevation_m)

    adj: dict[str, list[tuple[str, float, str]]] = {nid: [] for nid in j_map}
    pipe_items: list[PipeHydraulicItem] = []
    tot_hf = 0.0
    high_v: list[str] = []

    for r in pipes_df.itertuples(index=False):
        if str(r.status).lower() != "open":
            continue
        u, v = str(r.from_node), str(r.to_node)
        L = float(r.length_m)
        D = float(r.diameter_m)
        C = float(r.hazen_c)
        Q = max(0.0, float(r.flow_m3s))
        vel = (4.0 * Q) / (math.pi * D * D) if D > 0 else 0.0
        hf = 10.67 * L * (Q**1.852) / ((C**1.852) * (D**4.8704)) if (Q > 0 and D > 0) else 0.0
        flag_v = vel > max_velocity_threshold_ms
        if flag_v:
            high_v.append(str(r.pipe_id))
        tot_hf += hf
        pipe_items.append(
            PipeHydraulicItem(
                pipe_id=str(r.pipe_id),
                from_node=u,
                to_node=v,
                flow_m3s=round(Q, 3),
                diameter_m=round(D, 3),
                velocity_ms=round(vel, 3),
                head_loss_m=round(hf, 3),
                high_velocity_flag=flag_v,
            )
        )
        adj[u].append((v, hf, str(r.pipe_id)))

    # Shortest cumulative head-loss tree from source (directed downstream)
    hgl_map: dict[str, float] = {src: src_head}
    q = deque([src])
    while q:
        u = q.popleft()
        for v, hf, _ in adj.get(u, []):
            cand_hgl = hgl_map[u] - hf
            if v not in hgl_map or cand_hgl > hgl_map[v]:
                hgl_map[v] = cand_hgl
                q.append(v)

    node_items: list[ElevationProfileItem] = []
    low_p: list[str] = []
    for nid, jr in j_map.items():
        elev = float(jr.elevation_m)
        hgl = hgl_map.get(nid, elev)
        loss = src_head - hgl
        press = hgl - elev
        flag_p = nid != src and press < min_pressure_threshold_m
        if flag_p:
            low_p.append(nid)
        zname = str(getattr(jr, "zone_name", nid))
        node_items.append(
            ElevationProfileItem(
                node_id=nid,
                zone_name=zname,
                elevation_m=round(elev, 2),
                hgl_m=round(hgl, 2),
                head_loss_from_source_m=round(loss, 2),
                pressure_m=round(press, 2),
                low_pressure_flag=flag_p,
            )
        )

    j_press = [n.pressure_m for n in node_items if n.node_id != src]
    return HydraulicProfileReport(
        source_id=src,
        source_head_m=round(src_head, 2),
        min_pressure_m=round(min(j_press) if j_press else 0.0, 2),
        max_pressure_m=round(max(j_press) if j_press else 0.0, 2),
        max_velocity_ms=round(max((p.velocity_ms for p in pipe_items), default=0.0), 3),
        total_head_loss_m=round(tot_hf, 2),
        low_pressure_nodes=sorted(low_p),
        high_velocity_pipes=sorted(high_v),
        nodes=node_items,
        pipes=pipe_items,
    )
