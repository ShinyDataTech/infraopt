"""Recipe 2.6: Capacitated Vehicle Routing Problem with Time Windows (OR-Tools)."""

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


def solve_cvrptw(
    distance_matrix_m: list[list[int]],
    time_matrix_min: list[list[int]],
    demands: list[int],
    time_windows_min: list[tuple[int, int]],
    vehicle_capacities: list[int],
    depot_index: int = 0,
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
