"""Data contracts and topology audit for directed flow networks."""

import networkx as nx
import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series
from pydantic import BaseModel


class NetworkEdgeSchema(pa.DataFrameModel):
    edge_id: Series[str] = pa.Field(unique=True, str_matches=r"^[A-Za-z0-9\-_]+$")
    from_node: Series[str] = pa.Field(nullable=False)
    to_node: Series[str] = pa.Field(nullable=False)
    length_m: Series[float] = pa.Field(gt=0.0)
    capacity: Series[float] = pa.Field(gt=0.0)
    unit_cost: Series[float] = pa.Field(ge=0.0)

    @pa.dataframe_check
    def no_self_loops(cls, df: pd.DataFrame) -> Series[bool]:
        return df["from_node"].astype(str) != df["to_node"].astype(str)

    class Config:
        strict = False
        coerce = True


class TopologyReport(BaseModel):
    node_count: int
    edge_count: int
    is_weakly_connected: bool
    num_components: int
    missing_node_refs: list[str]
    net_demand_balance: float
    passed: bool
    issues: list[str]


def audit_directed_network(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    balance_tol: float = 1e-6,
) -> tuple[nx.DiGraph, TopologyReport]:
    """Validate directed network schema, referential integrity, mass balance, and connectivity."""
    issues: list[str] = []

    required_node_cols = {"node_id", "demand"}
    required_edge_cols = {"edge_id", "from_node", "to_node", "length_m", "capacity", "unit_cost"}
    missing_n = sorted(required_node_cols - set(nodes_df.columns))
    missing_e = sorted(required_edge_cols - set(edges_df.columns))
    if missing_n:
        issues.append(f"nodes_df missing required columns: {missing_n}")
    if missing_e:
        issues.append(f"edges_df missing required columns: {missing_e}")
    if missing_n or missing_e:
        return nx.DiGraph(), TopologyReport(
            node_count=len(nodes_df),
            edge_count=len(edges_df),
            is_weakly_connected=False,
            num_components=0,
            missing_node_refs=[],
            net_demand_balance=0.0,
            passed=False,
            issues=issues,
        )

    clean_edges = edges_df.copy()
    try:
        clean_edges = NetworkEdgeSchema.validate(clean_edges)
    except Exception as exc:
        issues.append(f"Edge schema validation failed: {exc}")

    # Check self-loops explicitly in case schema validation was skipped/caught
    self_loops = clean_edges[
        clean_edges["from_node"].astype(str) == clean_edges["to_node"].astype(str)
    ]
    if not self_loops.empty:
        issues.append(f"Self-loop edges detected: {self_loops['edge_id'].astype(str).tolist()[:5]}")

    known_nodes = set(nodes_df["node_id"].astype(str))
    referenced = set(clean_edges["from_node"].astype(str)) | set(
        clean_edges["to_node"].astype(str)
    )
    missing_refs = sorted(referenced - known_nodes)
    if missing_refs:
        issues.append(f"Edges reference unknown nodes: {missing_refs[:5]}")

    net_balance = float(nodes_df["demand"].sum())
    if abs(net_balance) > balance_tol:
        issues.append(f"Mass balance mismatch: sum(demand) = {net_balance:.4g}")

    graph = nx.DiGraph()
    for row in nodes_df.itertuples(index=False):
        graph.add_node(str(row.node_id), demand=float(row.demand))
    for row in clean_edges.itertuples(index=False):
        u, v = str(row.from_node), str(row.to_node)
        if u in known_nodes and v in known_nodes and u != v:
            graph.add_edge(
                u,
                v,
                edge_id=str(row.edge_id),
                length_m=float(row.length_m),
                capacity=float(row.capacity),
                unit_cost=float(row.unit_cost),
            )

    num_comp = nx.number_weakly_connected_components(graph) if len(graph) > 0 else 0
    is_conn = num_comp == 1 if len(graph) > 0 else False
    if not is_conn and len(graph) > 0:
        issues.append(f"Network is disconnected: {num_comp} weakly connected components.")

    return graph, TopologyReport(
        node_count=graph.number_of_nodes(),
        edge_count=graph.number_of_edges(),
        is_weakly_connected=is_conn,
        num_components=num_comp,
        missing_node_refs=missing_refs,
        net_demand_balance=round(net_balance, 8),
        passed=len(issues) == 0,
        issues=issues,
    )
