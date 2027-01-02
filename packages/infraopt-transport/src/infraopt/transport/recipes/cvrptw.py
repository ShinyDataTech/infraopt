"""Recipe 2.6: CVRPTW and Electric Vehicle (EV) range-constrained fleet routing (OR-Tools)."""

from ortools.constraint_solver import pywrapcp, routing_enums_pb2
from pydantic import BaseModel


class RouteStop(BaseModel):
    stop_index: int
    arrival_min: int
    cumulative_load: int


class VehicleRoute(BaseModel):
    vehicle_id: int
    total_distance_km: float
    total_load: int
    stops: list[RouteStop]


class CVRPTWResult(BaseModel):
    status: str
    total_distance_km: float
    vehicles_used: int
    routes: list[VehicleRoute]


class EVRouteSummary(BaseModel):
    vehicle_id: int
    total_distance_km: float
    total_load: int
    energy_used_kwh: float
    final_soc_pct: float
    operating_cost_dollar: float
    co2_kg: float
    stops: list[RouteStop]


class EVFleetResult(BaseModel):
    status: str
    usable_range_km: float
    vehicles_used: int
    total_distance_km: float
    total_energy_kwh: float
    ev_operating_cost_dollar: float
    diesel_baseline_cost_dollar: float
    cost_savings_dollar: float
    ev_co2_kg: float
    diesel_co2_kg: float
    co2_reduction_pct: float
    routes: list[EVRouteSummary]


def solve_cvrptw(
    distance_matrix_m: list[list[int]],
    time_matrix_min: list[list[int]],
    demands: list[int],
    time_windows_min: list[tuple[int, int]],
    vehicle_capacities: list[int],
    depot_index: int = 0,
    max_route_distance_m: int | None = None,
    time_limit_s: int = 5,
) -> CVRPTWResult:
    """Solve Capacitated Vehicle Routing with Time Windows using Google OR-Tools."""
    num_nodes = len(distance_matrix_m)
    num_vehicles = len(vehicle_capacities)

    manager = pywrapcp.RoutingIndexManager(num_nodes, num_vehicles, depot_index)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index: int, to_index: int) -> int:
        return int(
            distance_matrix_m[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)]
        )

    transit_cb_idx = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_cb_idx)

    if max_route_distance_m is not None:
        routing.AddDimension(
            transit_cb_idx,
            0,
            int(max_route_distance_m),
            True,
            "Distance",
        )

    def demand_callback(from_index: int) -> int:
        return int(demands[manager.IndexToNode(from_index)])

    demand_cb_idx = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_cb_idx,
        0,
        [int(c) for c in vehicle_capacities],
        True,
        "Capacity",
    )

    def time_callback(from_index: int, to_index: int) -> int:
        return int(time_matrix_min[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)])

    time_cb_idx = routing.RegisterTransitCallback(time_callback)
    routing.AddDimension(time_cb_idx, 60, 1440, False, "Time")
    time_dim = routing.GetDimensionOrDie("Time")
    for node_idx, (start_t, end_t) in enumerate(time_windows_min):
        index = manager.NodeToIndex(node_idx)
        time_dim.CumulVar(index).SetRange(int(start_t), int(end_t))

    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_params.time_limit.seconds = int(time_limit_s)

    solution = routing.SolveWithParameters(search_params)
    if not solution:
        return CVRPTWResult(
            status="no_solution_found",
            total_distance_km=0.0,
            vehicles_used=0,
            routes=[],
        )

    routes: list[VehicleRoute] = []
    total_dist_m = 0
    for v_id in range(num_vehicles):
        index = routing.Start(v_id)
        stops: list[RouteStop] = []
        route_dist = 0
        route_load = 0
        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            arr_t = int(solution.Min(time_dim.CumulVar(index)))
            route_load += int(demands[node])
            stops.append(RouteStop(stop_index=node, arrival_min=arr_t, cumulative_load=route_load))
            prev_idx = index
            index = solution.Value(routing.NextVar(index))
            route_dist += int(routing.GetArcCostForVehicle(prev_idx, index, v_id))

        if len(stops) > 1:
            # Append return-to-depot stop for clarity
            end_node = manager.IndexToNode(index)
            end_t = int(solution.Min(time_dim.CumulVar(index)))
            stops.append(
                RouteStop(stop_index=end_node, arrival_min=end_t, cumulative_load=route_load)
            )
            total_dist_m += route_dist
            routes.append(
                VehicleRoute(
                    vehicle_id=v_id,
                    total_distance_km=round(route_dist / 1000.0, 2),
                    total_load=route_load,
                    stops=stops,
                )
            )

    return CVRPTWResult(
        status="feasible_local_opt",
        total_distance_km=round(total_dist_m / 1000.0, 2),
        vehicles_used=len(routes),
        routes=routes,
    )


def solve_ev_vrptw(
    distance_matrix_m: list[list[int]],
    time_matrix_min: list[list[int]],
    demands: list[int],
    time_windows_min: list[tuple[int, int]],
    vehicle_capacities: list[int],
    battery_capacity_kwh: float = 40.0,
    kwh_per_km: float = 1.15,
    min_soc_pct: float = 15.0,
    energy_cost_per_kwh: float = 0.22,
    diesel_cost_per_km: float = 0.68,
    diesel_co2_kg_per_km: float = 0.82,
    grid_co2_kg_per_kwh: float = 0.12,
    depot_index: int = 0,
    time_limit_s: int = 5,
) -> EVFleetResult:
    """Solve EV-CVRPTW with battery SoC reserve constraint and compare vs. diesel baseline."""
    usable_kwh = battery_capacity_kwh * (1.0 - min_soc_pct / 100.0)
    usable_range_km = usable_kwh / kwh_per_km
    max_dist_m = int(round(usable_range_km * 1000.0))

    res = solve_cvrptw(
        distance_matrix_m=distance_matrix_m,
        time_matrix_min=time_matrix_min,
        demands=demands,
        time_windows_min=time_windows_min,
        vehicle_capacities=vehicle_capacities,
        depot_index=depot_index,
        max_route_distance_m=max_dist_m,
        time_limit_s=time_limit_s,
    )

    ev_routes: list[EVRouteSummary] = []
    tot_energy = 0.0
    tot_ev_cost = 0.0
    tot_ev_co2 = 0.0

    for r in res.routes:
        energy = r.total_distance_km * kwh_per_km
        final_soc = max(0.0, 100.0 * (1.0 - energy / battery_capacity_kwh))
        cost = energy * energy_cost_per_kwh
        co2 = energy * grid_co2_kg_per_kwh
        tot_energy += energy
        tot_ev_cost += cost
        tot_ev_co2 += co2
        ev_routes.append(
            EVRouteSummary(
                vehicle_id=r.vehicle_id,
                total_distance_km=r.total_distance_km,
                total_load=r.total_load,
                energy_used_kwh=round(energy, 2),
                final_soc_pct=round(final_soc, 1),
                operating_cost_dollar=round(cost, 2),
                co2_kg=round(co2, 2),
                stops=r.stops,
            )
        )

    diesel_cost = res.total_distance_km * diesel_cost_per_km
    diesel_co2 = res.total_distance_km * diesel_co2_kg_per_km
    co2_red_pct = ((diesel_co2 - tot_ev_co2) / diesel_co2) * 100.0 if diesel_co2 > 0 else 0.0

    return EVFleetResult(
        status=res.status,
        usable_range_km=round(usable_range_km, 2),
        vehicles_used=res.vehicles_used,
        total_distance_km=res.total_distance_km,
        total_energy_kwh=round(tot_energy, 2),
        ev_operating_cost_dollar=round(tot_ev_cost, 2),
        diesel_baseline_cost_dollar=round(diesel_cost, 2),
        cost_savings_dollar=round(diesel_cost - tot_ev_cost, 2),
        ev_co2_kg=round(tot_ev_co2, 2),
        diesel_co2_kg=round(diesel_co2, 2),
        co2_reduction_pct=round(co2_red_pct, 1),
        routes=ev_routes,
    )
