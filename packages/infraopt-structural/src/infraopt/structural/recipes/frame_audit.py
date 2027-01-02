"""Recipes 5.1 & 5.1b: 2D truss Maxwell stability audit and direct stiffness K*u=f analysis."""

import math

import networkx as nx
import numpy as np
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


class NodeDisplacementItem(BaseModel):
    node_id: str
    ux_mm: float
    uy_mm: float
    disp_mag_mm: float
    rx_kn: float
    ry_kn: float


class MemberForceItem(BaseModel):
    member_id: str
    from_node: str
    to_node: str
    length_m: float
    area_mm2: float
    axial_force_kn: float
    axial_stress_mpa: float
    force_type: str


class TrussAnalysisResult(BaseModel):
    status: str
    max_deflection_mm: float
    max_tension_kn: float
    max_compression_kn: float
    total_mass_kg: float
    eq_residual_x_kn: float
    eq_residual_y_kn: float
    nodes: list[NodeDisplacementItem]
    members: list[MemberForceItem]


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


def compute_truss_stiffness_and_reactions(
    nodes_df: pd.DataFrame,
    members_df: pd.DataFrame,
    density_kg_m3: float = 7850.0,
) -> TrussAnalysisResult:
    """Solve 2D pin-jointed truss via Direct Stiffness Method (K u = f) in SI (kN, m)."""
    nodes = nodes_df["node_id"].astype(str).tolist()
    n_idx = {nid: i for i, nid in enumerate(nodes)}
    ndof = 2 * len(nodes)
    coords = {str(r.node_id): (float(r.x_m), float(r.y_m)) for r in nodes_df.itertuples(index=False)}

    K = np.zeros((ndof, ndof), dtype=float)
    f_ext = np.zeros(ndof, dtype=float)
    fixed_dofs: list[int] = []
    for r in nodes_df.itertuples(index=False):
        i = n_idx[str(r.node_id)]
        f_ext[2 * i] = float(r.fx_kn)
        f_ext[2 * i + 1] = float(r.fy_kn)
        if bool(r.fix_x):
            fixed_dofs.append(2 * i)
        if bool(r.fix_y):
            fixed_dofs.append(2 * i + 1)

    mem_meta = []
    total_mass = 0.0
    for mr in members_df.itertuples(index=False):
        u, v = str(mr.from_node), str(mr.to_node)
        x1, y1 = coords[u]
        x2, y2 = coords[v]
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        c, s = dx / L, dy / L
        area_m2 = float(mr.area_mm2) * 1e-6
        e_kn_m2 = float(mr.e_mpa) * 1e3  # 1 MPa = 1000 kN/m2
        k_axial = (e_kn_m2 * area_m2) / L  # kN/m
        total_mass += density_kg_m3 * area_m2 * L

        k_elem = k_axial * np.array(
            [
                [c * c, c * s, -c * c, -c * s],
                [c * s, s * s, -c * s, -s * s],
                [-c * c, -c * s, c * c, c * s],
                [-c * s, -s * s, c * s, s * s],
            ],
            dtype=float,
        )
        i1, i2 = n_idx[u], n_idx[v]
        dofs = [2 * i1, 2 * i1 + 1, 2 * i2, 2 * i2 + 1]
        for a in range(4):
            for b in range(4):
                K[dofs[a], dofs[b]] += k_elem[a, b]
        mem_meta.append((str(mr.member_id), u, v, L, float(mr.area_mm2), k_axial, c, s, dofs))

    free_dofs = [d for d in range(ndof) if d not in fixed_dofs]
    u_vec = np.zeros(ndof, dtype=float)
    K_ff = K[np.ix_(free_dofs, free_dofs)]
    try:
        u_vec[free_dofs] = np.linalg.solve(K_ff, f_ext[free_dofs])
    except np.linalg.LinAlgError:
        return TrussAnalysisResult(
            status="singular_stiffness_matrix",
            max_deflection_mm=0.0,
            max_tension_kn=0.0,
            max_compression_kn=0.0,
            total_mass_kg=round(total_mass, 2),
            eq_residual_x_kn=0.0,
            eq_residual_y_kn=0.0,
            nodes=[],
            members=[],
        )

    f_react = K @ u_vec - f_ext
    node_items: list[NodeDisplacementItem] = []
    sum_rx = 0.0
    sum_ry = 0.0
    for r in nodes_df.itertuples(index=False):
        nid = str(r.node_id)
        i = n_idx[nid]
        ux_mm = u_vec[2 * i] * 1000.0
        uy_mm = u_vec[2 * i + 1] * 1000.0
        rx = float(f_react[2 * i]) if bool(r.fix_x) else 0.0
        ry = float(f_react[2 * i + 1]) if bool(r.fix_y) else 0.0
        sum_rx += rx
        sum_ry += ry
        node_items.append(
            NodeDisplacementItem(
                node_id=nid,
                ux_mm=round(float(ux_mm), 3),
                uy_mm=round(float(uy_mm), 3),
                disp_mag_mm=round(float(math.hypot(ux_mm, uy_mm)), 3),
                rx_kn=round(rx, 2),
                ry_kn=round(ry, 2),
            )
        )

    mem_items: list[MemberForceItem] = []
    for mid, u, v, L, area_mm2, k_axial, c, s, dofs in mem_meta:
        du = u_vec[dofs]
        # Tension positive: elongation = (u2 - u1)*c + (v2 - v1)*s
        elong = (du[2] - du[0]) * c + (du[3] - du[1]) * s
        force_kn = float(k_axial * elong)
        stress_mpa = force_kn * 1000.0 / area_mm2
        ftype = "Tension" if force_kn > 1e-2 else ("Compression" if force_kn < -1e-2 else "Zero")
        mem_items.append(
            MemberForceItem(
                member_id=mid,
                from_node=u,
                to_node=v,
                length_m=round(L, 3),
                area_mm2=round(area_mm2, 1),
                axial_force_kn=round(force_kn, 2),
                axial_stress_mpa=round(stress_mpa, 2),
                force_type=ftype,
            )
        )

    forces = [m.axial_force_kn for m in mem_items]
    eq_x = float(nodes_df["fx_kn"].sum()) + sum_rx
    eq_y = float(nodes_df["fy_kn"].sum()) + sum_ry
    return TrussAnalysisResult(
        status="ok",
        max_deflection_mm=round(max((n.disp_mag_mm for n in node_items), default=0.0), 3),
        max_tension_kn=round(max((f for f in forces if f > 0), default=0.0), 2),
        max_compression_kn=round(min((f for f in forces if f < 0), default=0.0), 2),
        total_mass_kg=round(total_mass, 2),
        eq_residual_x_kn=round(eq_x, 4),
        eq_residual_y_kn=round(eq_y, 4),
        nodes=node_items,
        members=mem_items,
    )
