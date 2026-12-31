"""Recipe 5.1: 2D pin-jointed truss topology, support, and Maxwell stability audit."""

import math

import networkx as nx
import pandas as pd
from pydantic import BaseModel


class StructuralAuditReport(BaseModel):
    node_count: int
    member_count: int
    reaction_count: int
    maxwell_index: int
    stability_class: str
    zero_length_members: list[str]
    orphan_nodes: list[str]
    net_fx_kn: float
    net_fy_kn: float
    passed: bool
    issues: list[str]


def audit_2d_truss(
    nodes_df: pd.DataFrame,
    members_df: pd.DataFrame,
    min_length_m: float = 1e-4,
) -> tuple[nx.Graph, StructuralAuditReport]:
    """Audit connectivity, zero-length bars, supports, and Maxwell's criterion for a 2D truss."""
    issues: list[str] = []
    known_nodes = set(nodes_df["node_id"].astype(str))
    node_coords: dict[str, tuple[float, float]] = {}

    graph = nx.Graph()
    reactions = 0
    for r in nodes_df.itertuples(index=False):
        nid = str(r.node_id)
        x, y = float(r.x_m), float(r.y_m)
        node_coords[nid] = (x, y)
        if bool(r.fix_x):
            reactions += 1
        if bool(r.fix_y):
            reactions += 1
        graph.add_node(nid, x_m=x, y_m=y, fx_kn=float(r.fx_kn), fy_kn=float(r.fy_kn))

    if reactions < 3:
        issues.append(f"Insufficient supports: {reactions} reaction(s) found; 2D stability needs >= 3.")

    zero_len: list[str] = []
    valid_members = 0
    for r in members_df.itertuples(index=False):
        mid = str(r.member_id)
        u, v = str(r.from_node), str(r.to_node)
        if u not in known_nodes or v not in known_nodes:
            issues.append(f"Member {mid} references unknown node(s): ({u}, {v}).")
            continue
        x1, y1 = node_coords[u]
        x2, y2 = node_coords[v]
        length = math.hypot(x2 - x1, y2 - y1)
        if length < min_length_m:
            zero_len.append(mid)
            continue
        valid_members += 1
        graph.add_edge(
            u, v, member_id=mid, length_m=length, area_mm2=float(r.area_mm2), e_mpa=float(r.e_mpa)
        )

    if zero_len:
        issues.append(f"{len(zero_len)} near-zero-length member(s) detected: {zero_len[:5]}")

    orphans = [nid for nid, deg in graph.degree() if deg == 0]
    if orphans:
        issues.append(f"{len(orphans)} orphan node(s) have zero connected members.")

    if len(graph) > 0 and nx.number_connected_components(graph) > 1:
        issues.append("Structural graph is disconnected into multiple components.")

    j = len(nodes_df)
    m = valid_members
    maxwell_d = m + reactions - 2 * j
    if maxwell_d < 0:
        stab = "unstable_mechanism"
        issues.append(f"Maxwell's rule failed: m + r - 2j = {maxwell_d} < 0.")
    elif maxwell_d == 0:
        stab = "statically_determinate"
    else:
        stab = "statically_indeterminate"

    report = StructuralAuditReport(
        node_count=j,
        member_count=m,
        reaction_count=reactions,
        maxwell_index=maxwell_d,
        stability_class=stab,
        zero_length_members=zero_len,
        orphan_nodes=orphans,
        net_fx_kn=round(float(nodes_df["fx_kn"].sum()), 2),
        net_fy_kn=round(float(nodes_df["fy_kn"].sum()), 2),
        passed=len(issues) == 0,
        issues=issues,
    )
    return graph, report
