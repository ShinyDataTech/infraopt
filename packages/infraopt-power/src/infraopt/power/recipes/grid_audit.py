"""Recipe 4.1: Power grid topology, slack bus, reactance, and capacity adequacy audit."""

import networkx as nx
import pandas as pd
from pydantic import BaseModel


class GridAuditReport(BaseModel):
    bus_count: int
    in_service_lines: int
    generator_count: int
    slack_buses: list[str]
    total_load_mw: float
    total_gen_max_mw: float
    reserve_margin_pct: float
    islanded_buses: list[str]
    invalid_reactance_lines: list[str]
    passed: bool
    issues: list[str]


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
    bad_x: list[str] = []
    for r in lines_df.itertuples(index=False):
        if str(r.status).lower() != "in_service":
            continue
        u, v = str(r.from_bus), str(r.to_bus)
        if u not in known_buses or v not in known_buses:
            issues.append(f"Line {r.line_id} references unknown bus(es): ({u}, {v}).")
            continue
        x_pu = float(r.x_pu)
        if x_pu <= 0.0:
            bad_x.append(str(r.line_id))
            continue
        in_service += 1
        graph.add_edge(u, v, line_id=str(r.line_id), x_pu=x_pu, limit_mw=float(r.limit_mw))

    if bad_x:
        issues.append(f"{len(bad_x)} line(s) have non-positive reactance x_pu <= 0.")

    islanded: list[str] = []
    if slack_buses and slack_buses[0] in graph:
        main_comp = nx.node_connected_component(graph, slack_buses[0])
        islanded = sorted(known_buses - main_comp)
    elif len(graph) > 0:
        comps = sorted(nx.connected_components(graph), key=len, reverse=True)
        islanded = sorted(known_buses - comps[0])

    if islanded:
        issues.append(f"{len(islanded)} bus(es) are electrically islanded from the main grid.")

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
        generator_count=len(generators_df),
        slack_buses=slack_buses,
        total_load_mw=round(total_load, 2),
        total_gen_max_mw=round(total_gen_max, 2),
        reserve_margin_pct=round(margin_pct, 1),
        islanded_buses=islanded,
        invalid_reactance_lines=bad_x,
        passed=len(issues) == 0,
        issues=issues,
    )
    return graph, report
