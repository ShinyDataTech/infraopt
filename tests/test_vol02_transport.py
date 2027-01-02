"""Tests verifying all 12 Volume 2 transportation & mobility recipes."""

import pandas as pd
import pytest

from infraopt.transport.recipes.corridor_mrr import solve_corridor_mrr
from infraopt.transport.recipes.crew_rostering import solve_crew_set_cover
from infraopt.transport.recipes.cvrptw import solve_cvrptw
from infraopt.transport.recipes.maxband import solve_maxband_corridor
from infraopt.transport.recipes.od_skim import validate_and_skim_od
from infraopt.transport.recipes.pricing_and_dndp import (
    compute_first_best_tolls,
    screen_capacity_upgrades,
)
from infraopt.transport.recipes.safe_ramp_metering import project_safe_ramp_metering
from infraopt.transport.recipes.signal_mpc import solve_intersection_mpc_step
from infraopt.transport.recipes.stochastic_drt import solve_stochastic_drt_fleet
from infraopt.transport.recipes.traffic_assignment import solve_traffic_assignment
from infraopt.transport.recipes.transit_frequency import solve_transit_frequencies
from infraopt.transport.recipes.workzone_scheduler import solve_workzone_schedule


def _sample_links_od():
    links = pd.DataFrame(
        [
            {"link_id": "L1", "from_node": "A", "to_node": "B", "length_km": 3.0, "free_speed_kmh": 60.0, "capacity_vph": 1000.0},
            {"link_id": "L2", "from_node": "A", "to_node": "C", "length_km": 2.5, "free_speed_kmh": 50.0, "capacity_vph": 800.0},
            {"link_id": "L3", "from_node": "B", "to_node": "D", "length_km": 2.5, "free_speed_kmh": 50.0, "capacity_vph": 800.0},
            {"link_id": "L4", "from_node": "C", "to_node": "D", "length_km": 3.0, "free_speed_kmh": 60.0, "capacity_vph": 1000.0},
            {"link_id": "L5", "from_node": "B", "to_node": "C", "length_km": 1.2, "free_speed_kmh": 40.0, "capacity_vph": 600.0},
        ]
    )
    od = pd.DataFrame([{"origin": "A", "destination": "D", "trips_vph": 1800.0}])
    return links, od


def test_od_skim_and_assignment_poa():
    links, od = _sample_links_od()
    skim = validate_and_skim_od(links, od)
    assert len(skim.unreachable_pairs) == 0
    assert skim.free_flow_vht > 0.0

    ue = solve_traffic_assignment(links, od, mode="UE")
    so = solve_traffic_assignment(links, od, mode="SO")
    assert ue.total_vht >= so.total_vht - 0.1

    tolls = compute_first_best_tolls(links, od)
    assert tolls.price_of_anarchy >= 0.999

    cands = pd.DataFrame([{"link_id": "L1", "added_capacity_vph": 400.0, "capex_dollar": 1_000_000.0}])
    ranked = screen_capacity_upgrades(links, od, cands)
    assert len(ranked) == 1


def test_maxband_corridor():
    sigs = pd.DataFrame(
        [
            {"signal_id": "S1", "distance_m": 0.0, "red_fraction": 0.45},
            {"signal_id": "S2", "distance_m": 400.0, "red_fraction": 0.42},
            {"signal_id": "S3", "distance_m": 850.0, "red_fraction": 0.48},
        ]
    )
    res = solve_maxband_corridor(sigs, cycle_length_s=90.0, design_speed_kmh=50.0)
    assert res.status.lower() == "optimal"
    assert res.outbound_band_s > 0.0
    assert res.inbound_band_s == pytest.approx(res.outbound_band_s, abs=0.2)


def test_signal_mpc_step():
    res = solve_intersection_mpc_step(
        current_queues_veh=[10.0, 2.0],
        max_queues_veh=[15.0, 15.0],
        arrival_rates_vps=[0.18, 0.12],
        sat_flows_vps=[0.5, 0.5],
        cycle_length_s=90.0,
        lost_time_s=10.0,
    )
    assert sum(res.green_times_s) == pytest.approx(80.0, abs=0.5)
    assert res.green_times_s[0] >= res.green_times_s[1]


def test_cvrptw_ortools():
    dist = [
        [0, 2000, 3000, 4000],
        [2000, 0, 1500, 3500],
        [3000, 1500, 0, 2000],
        [4000, 3500, 2000, 0],
    ]
    tmat = [[d // 500 for d in row] for row in dist]
    demands = [0, 4, 5, 4]
    tw = [(0, 120)] * 4
    res = solve_cvrptw(dist, tmat, demands, tw, vehicle_capacities=[10, 10], time_limit_s=3)
    assert res.vehicles_used == 2
    assert res.total_distance_km > 0.0


def test_transit_frequencies_and_crew_roster():
    lines = pd.DataFrame(
        [
            {"line_id": "R1", "round_trip_min": 60.0, "hourly_pax": 600.0, "peak_segment_pax_h": 300.0, "max_headway_min": 15.0},
            {"line_id": "R2", "round_trip_min": 45.0, "hourly_pax": 300.0, "peak_segment_pax_h": 150.0, "max_headway_min": 20.0},
        ]
    )
    freq = solve_transit_frequencies(lines, max_fleet_size=20)
    assert freq.status.lower() == "optimal"
    assert freq.total_fleet_used <= 20

    duties = pd.DataFrame(
        [
            {"duty_id": "D1", "covered_pieces": ["P1", "P2"], "paid_hours": 4.0, "cost_dollar": 200.0},
            {"duty_id": "D2", "covered_pieces": ["P3"], "paid_hours": 3.0, "cost_dollar": 150.0},
            {"duty_id": "D3", "covered_pieces": ["P1", "P2", "P3"], "paid_hours": 6.0, "cost_dollar": 400.0},
        ]
    )
    crew = solve_crew_set_cover(["P1", "P2", "P3"], duties)
    assert crew.total_cost_dollar == pytest.approx(350.0)
    assert set(crew.selected_duty_ids) == {"D1", "D2"}


def test_corridor_mrr_and_workzone_scheduler():
    segs = pd.DataFrame(
        [
            {"segment_id": "S1", "corridor_id": "C1", "lane_km": 2.0, "initial_pci": 62.0, "annual_decay_pci": 4.0},
            {"segment_id": "S2", "corridor_id": "C1", "lane_km": 1.5, "initial_pci": 58.0, "annual_decay_pci": 4.5},
        ]
    )
    treats = pd.DataFrame(
        [
            {"treatment": "do_nothing", "cost_per_lane_km": 0.0, "pci_jump": 0.0},
            {"treatment": "chipseal", "cost_per_lane_km": 25_000.0, "pci_jump": 18.0},
            {"treatment": "overlay", "cost_per_lane_km": 65_000.0, "pci_jump": 35.0},
        ]
    )
    mrr = solve_corridor_mrr(segs, treats, annual_budget_dollar=250_000.0, horizon_years=5, min_pci=45.0)
    assert mrr.status.lower() == "optimal"
    assert mrr.avg_final_pci >= 45.0

    modes = pd.DataFrame(
        [
            {"project_id": "WZ1", "mode": "night", "duration_slots": 4, "crews_required": 1, "direct_cost_dollar": 85_000.0, "detour_cost_dollar": 20_000.0},
            {"project_id": "WZ1", "mode": "weekend", "duration_slots": 2, "crews_required": 1, "direct_cost_dollar": 62_000.0, "detour_cost_dollar": 55_000.0},
            {"project_id": "WZ2", "mode": "night", "duration_slots": 3, "crews_required": 1, "direct_cost_dollar": 70_000.0, "detour_cost_dollar": 18_000.0},
            {"project_id": "WZ2", "mode": "weekend", "duration_slots": 2, "crews_required": 1, "direct_cost_dollar": 52_000.0, "detour_cost_dollar": 42_000.0},
        ]
    )
    wz = solve_workzone_schedule(modes, conflict_pairs=[("WZ1", "WZ2")], horizon_slots=20)
    assert wz.status in {"OPTIMAL", "FEASIBLE"}
    assert len(wz.schedule) == 2
    s1, s2 = wz.schedule
    assert s1.end_slot <= s2.start_slot or s2.end_slot <= s1.start_slot


def test_stochastic_drt_and_ramp_shield():
    scens = pd.DataFrame(
        [
            {"zone_id": "Z1", "scenario_id": "Low", "prob": 0.3, "demand_trips_h": 12.0},
            {"zone_id": "Z1", "scenario_id": "High", "prob": 0.7, "demand_trips_h": 32.0},
        ]
    )
    drt = solve_stochastic_drt_fleet(scens)
    assert drt.status.lower() == "optimal"
    assert drt.total_fleet_committed > 0.0

    shield = project_safe_ramp_metering(
        raw_rates_vph=[800.0, 900.0],
        min_rates_vph=[200.0, 200.0],
        max_rates_vph=[1000.0, 1000.0],
        mainline_upstream_vph=3800.0,
        bottleneck_cap_vph=5000.0,
    )
    assert shield.was_modified is True
    assert shield.total_inflow_vph <= 5000.1
