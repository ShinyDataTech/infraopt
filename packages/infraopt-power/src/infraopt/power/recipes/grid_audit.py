"""Recipes 4.1 & 4.1b: Power grid topology audit and per-unit/DC-loading profile."""

import math

import networkx as nx
import numpy as np
import pandas as pd
from pydantic import BaseModel


class GridAuditReport(BaseModel):
    bus_count: int
    in_service_lines: int
    out_of_service_lines: int
    generator_count: int
    slack_buses: list[str]
    total_load_mw: float
    total_gen_max_mw: float
    reserve_margin_pct: float
    islanded_buses: list[str]
    invalid_reactance_lines: list[str]
    unknown_gen_buses: list[str]
    bridge_lines: list[str]
    dead_end_buses: list[str]
    passed: bool
    issues: list[str]


class BusProfileItem(BaseModel):
    bus_id: str
    bus_name: str
    bus_type: str
    base_kv: float
    load_mw: float
    gen_max_mw: float
    net_inj_est_mw: float
    degree: int
    angle_deg_est: float


class LineProfileItem(BaseModel):
    line_id: str
    from_bus: str
    to_bus: str
    x_pu: float
    x_ohm: float
    susceptance_mva_rad: float
    limit_mw: float
    dc_flow_est_mw: float
    loading_pct_est: float
    is_bridge: bool
    overloaded_flag: bool


class PerUnitNetworkProfile(BaseModel):
    base_mva: float
    base_kv_ref: float
    z_base_ohm: float
    slack_bus: str
    max_loading_pct: float
    total_abs_angle_span_deg: float
    overloaded_lines: list[str]
    bridge_lines: list[str]
    buses: list[BusProfileItem]
    lines: list[LineProfileItem]


def audit_power_grid(
    buses_df: pd.DataFrame,
    lines_df: pd.DataFrame,
    generators_df: pd.DataFrame,
) -> tuple[nx.Graph, GridAuditReport]:
    """Audit connectivity, slack bus, reactance signs, and capacity adequacy before OPF/ED."""
    issues: list[str] = []
    known_buses = set(buses_df["bus_id"].astype(str))
    slack_buses = [
        str(r.bus_id)
        for r in buses_df.itertuples(index=False)
        if str(r.bus_type).lower() == "slack"
    ]
    if len(slack_buses) == 0:
        issues.append("No slack (reference) bus found. Designate exactly one bus as 'slack'.")
    elif len(slack_buses) > 1:
        issues.append(f"Multiple slack buses found ({slack_buses}); keep one per connected island.")

    graph = nx.Graph()
    for r in buses_df.itertuples(index=False):
        bid = str(r.bus_id)
        graph.add_node(bid, bus_type=str(r.bus_type).lower(), load_mw=float(r.load_mw))

    in_service = 0
    out_service = 0
    bad_x: list[str] = []
    for r in lines_df.itertuples(index=False):
        status = str(r.status).lower()
        if status != "in_service":
            out_service += 1
            continue
        u, v = str(r.from_bus), str(r.to_bus)
        if u not in known_buses or v not in known_buses:
            issues.append(f"Line {r.line_id} references unknown bus(es): ({u}, {v}).")
            continue
        x_pu = float(r.x_pu)
        limit_mw = float(r.limit_mw)
        if x_pu <= 0.0:
            bad_x.append(str(r.line_id))
            continue
        if limit_mw <= 0.0:
            issues.append(f"Line {r.line_id} has non-positive thermal limit ({limit_mw} MW).")
            continue
        in_service += 1
        graph.add_edge(u, v, line_id=str(r.line_id), x_pu=x_pu, limit_mw=limit_mw)

    if bad_x:
        issues.append(f"{len(bad_x)} line(s) have non-positive reactance x_pu <= 0.")

    unknown_gen_buses = sorted(
        {str(b) for b in generators_df["bus_id"].astype(str) if str(b) not in known_buses}
    )
    if unknown_gen_buses:
        issues.append(f"Generator(s) attached to unknown bus(es): {unknown_gen_buses}.")

    islanded: list[str] = []
    if slack_buses and slack_buses[0] in graph:
        main_comp = nx.node_connected_component(graph, slack_buses[0])
        islanded = sorted(known_buses - main_comp)
    elif len(graph) > 0:
        comps = sorted(nx.connected_components(graph), key=len, reverse=True)
        islanded = sorted(known_buses - comps[0])

    if islanded:
        issues.append(f"{len(islanded)} bus(es) are electrically islanded from the main grid.")

    # Bridge lines (N-1 islanding risk) and radial dead-end buses (advisory)
    bridges: list[str] = []
    if graph.number_of_edges() > 0:
        for u, v in nx.bridges(graph):
            edata = graph.get_edge_data(u, v)
            if edata and "line_id" in edata:
                bridges.append(str(edata["line_id"]))
    dead_ends = sorted(b for b in graph.nodes() if graph.degree(b) == 1)

    total_load = float(buses_df["load_mw"].sum())
    total_gen_max = float(generators_df["p_max_mw"].sum())
    if total_gen_max < total_load - 1e-6:
        issues.append(
            f"Generation shortfall: total p_max ({total_gen_max:.1f} MW) < load ({total_load:.1f} MW)."
        )
    margin_pct = ((total_gen_max - total_load) / total_load) * 100.0 if total_load > 0 else 0.0

    report = GridAuditReport(
        bus_count=graph.number_of_nodes(),
        in_service_lines=in_service,
        out_of_service_lines=out_service,
        generator_count=len(generators_df),
        slack_buses=slack_buses,
        total_load_mw=round(total_load, 2),
        total_gen_max_mw=round(total_gen_max, 2),
        reserve_margin_pct=round(margin_pct, 1),
        islanded_buses=islanded,
        invalid_reactance_lines=bad_x,
        unknown_gen_buses=unknown_gen_buses,
        bridge_lines=sorted(bridges),
        dead_end_buses=dead_ends,
        passed=len(issues) == 0,
        issues=issues,
    )
    return graph, report


def compute_per_unit_network_profile(
    buses_df: pd.DataFrame,
    lines_df: pd.DataFrame,
    generators_df: pd.DataFrame,
    base_mva: float = 100.0,
) -> PerUnitNetworkProfile:
    """Compute per-unit base impedance, susceptances, bridge flags, and lossless DC power flow."""
    buses = buses_df["bus_id"].astype(str).tolist()
    b_idx = {b: i for i, b in enumerate(buses)}
    b_map = {str(r.bus_id): r for r in buses_df.itertuples(index=False)}
    active = lines_df[lines_df["status"].str.lower() == "in_service"].copy()

    slack_buses = [b for b in buses if str(b_map[b].bus_type).lower() == "slack"]
    if not slack_buses:
        raise ValueError("Per-unit network profile requires one bus with bus_type == 'slack'.")
    slack = slack_buses[0]
    base_kv_ref = float(b_map[slack].base_kv)
    z_base_ohm = (base_kv_ref**2) / base_mva

    gen_max_by_bus = {b: 0.0 for b in buses}
    for r in generators_df.itertuples(index=False):
        bid = str(r.bus_id)
        if bid in gen_max_by_bus:
            gen_max_by_bus[bid] += float(r.p_max_mw)

    # Estimate pro-rata generation dispatch to match total load for pre-OPF loading screen
    total_load = sum(float(b_map[b].load_mw) for b in buses)
    total_gen_max = sum(gen_max_by_bus.values())
    scale = total_load / total_gen_max if total_gen_max > 0 else 0.0
    p_inj = np.array(
        [gen_max_by_bus[b] * scale - float(b_map[b].load_mw) for b in buses], dtype=float
    )

    n = len(buses)
    b_mat = np.zeros((n, n), dtype=float)
    graph = nx.Graph()
    graph.add_nodes_from(buses)
    for r in active.itertuples(index=False):
        u, v = str(r.from_bus), str(r.to_bus)
        x_pu = float(r.x_pu)
        if x_pu <= 0.0 or u not in b_idx or v not in b_idx:
            continue
        sus = base_mva / x_pu
        iu, iv = b_idx[u], b_idx[v]
        b_mat[iu, iu] += sus
        b_mat[iv, iv] += sus
        b_mat[iu, iv] -= sus
        b_mat[iv, iu] -= sus
        graph.add_edge(u, v, line_id=str(r.line_id))

    bridge_ids: set[str] = set()
    for u, v in nx.bridges(graph):
        edata = graph.get_edge_data(u, v)
        if edata and "line_id" in edata:
            bridge_ids.add(str(edata["line_id"]))

    s_i = b_idx[slack]
    keep = [i for i in range(n) if i != s_i]
    theta = np.zeros(n, dtype=float)
    if keep:
        b_red = b_mat[np.ix_(keep, keep)]
        p_red = p_inj[keep]
        theta_red = np.linalg.lstsq(b_red, p_red, rcond=None)[0]
        for k, idx in enumerate(keep):
            theta[idx] = theta_red[k]

    bus_items: list[BusProfileItem] = []
    for b in buses:
        r = b_map[b]
        i = b_idx[b]
        bus_items.append(
            BusProfileItem(
                bus_id=b,
                bus_name=str(getattr(r, "bus_name", b)),
                bus_type=str(r.bus_type).lower(),
                base_kv=round(float(r.base_kv), 1),
                load_mw=round(float(r.load_mw), 2),
                gen_max_mw=round(gen_max_by_bus[b], 2),
                net_inj_est_mw=round(float(p_inj[i]), 2),
                degree=int(graph.degree(b)),
                angle_deg_est=round(math.degrees(float(theta[i])), 2),
            )
        )

    line_items: list[LineProfileItem] = []
    overloaded: list[str] = []
    for r in active.itertuples(index=False):
        u, v = str(r.from_bus), str(r.to_bus)
        x_pu = float(r.x_pu)
        limit_mw = float(r.limit_mw)
        sus = base_mva / x_pu
        kv_u = float(b_map[u].base_kv)
        x_ohm = x_pu * ((kv_u**2) / base_mva)
        flow = sus * (theta[b_idx[u]] - theta[b_idx[v]])
        loading = (abs(flow) / limit_mw) * 100.0 if limit_mw > 0 else 0.0
        flag = loading > 100.0
        lid = str(r.line_id)
        if flag:
            overloaded.append(lid)
        line_items.append(
            LineProfileItem(
                line_id=lid,
                from_bus=u,
                to_bus=v,
                x_pu=round(x_pu, 4),
                x_ohm=round(x_ohm, 2),
                susceptance_mva_rad=round(sus, 2),
                limit_mw=round(limit_mw, 2),
                dc_flow_est_mw=round(float(flow), 2),
                loading_pct_est=round(float(loading), 1),
                is_bridge=lid in bridge_ids,
                overloaded_flag=flag,
            )
        )

    angles_deg = [bi.angle_deg_est for bi in bus_items]
    return PerUnitNetworkProfile(
        base_mva=round(base_mva, 1),
        base_kv_ref=round(base_kv_ref, 1),
        z_base_ohm=round(z_base_ohm, 2),
        slack_bus=slack,
        max_loading_pct=round(max((li.loading_pct_est for li in line_items), default=0.0), 1),
        total_abs_angle_span_deg=round(max(angles_deg) - min(angles_deg), 2) if angles_deg else 0.0,
        overloaded_lines=sorted(overloaded),
        bridge_lines=sorted(bridge_ids),
        buses=bus_items,
        lines=line_items,
    )
