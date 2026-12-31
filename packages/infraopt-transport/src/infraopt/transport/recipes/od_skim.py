"""Recipe 2.1: Road graph construction, OD connectivity audit, and free-flow skims."""

import networkx as nx
import pandas as pd
from pydantic import BaseModel, Field


class ODSkimReport(BaseModel):
    link_count: int
    od_pairs_checked: int
    total_trips_vph: float
    unreachable_pairs: list[tuple[str, str]]
    free_flow_vht: float = Field(description="Baseline free-flow Vehicle-Hours Traveled")
    skim_df_records: list[dict[str, float | str]]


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
