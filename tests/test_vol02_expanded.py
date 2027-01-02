"""Tests for expanded Volume 2 transportation & mobility recipes and VRIA datasets."""

import math
from pathlib import Path

import pandas as pd

from infraopt.transport import (
    compare_bundled_vs_unbundled_mrr,
    demo_braess_paradox,
    estimate_gravity_od_matrix,
    evaluate_cordon_toll,
    evaluate_workzone_rerouting_impact,
    run_demand_sensitivity_poa,
    simulate_intersection_mpc_horizon,
    simulate_shielded_corridor_episode,
    solve_budgeted_dndp_portfolio,
    solve_cvar_drt_fleet,
    solve_ev_vrptw,
    solve_turn_penalty_dual_graph,
    solve_vehicle_blocking_and_crew,
    square_root_frequency_baseline,
    sweep_drt_risk_frontier,
    sweep_maxband_cycle_speed,
    sweep_mrr_budget,
    sweep_transit_fleet_pareto,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "datasets" / "vol02"


def test_ch01_dual_graph_and_gravity_od():
    links = pd.read_csv(DATA_DIR / "veridia_road_links.csv")
    turns = pd.read_csv(DATA_DIR / "veridia_turns.csv")
    res = solve_turn_penalty_dual_graph(links, turns, origin="N1", destination="N5")
    assert res.dual_time_min >= res.primal_time_min
    assert res.banned_turns_count >= 1

    grav = estimate_gravity_od_matrix(
        zones=["Z1", "Z2", "Z3", "Z4"],
        productions=[600.0, 500.0, 400.0, 300.0],
        attractions=[450.0, 550.0, 450.0, 350.0],
        impedance_min=[
            [0.0, 8.0, 14.0, 20.0],
            [8.0, 0.0, 10.0, 16.0],
            [14.0, 10.0, 0.0, 9.0],
            [20.0, 16.0, 9.0, 0.0],
        ],
    )
    assert grav.max_balance_error < 1e-2
    assert grav.total_trips_vph > 1790.0


def test_ch02_demand_sweep_and_braess():
    links = pd.read_csv(DATA_DIR / "veridia_road_links.csv")
    od = pd.read_csv(DATA_DIR / "veridia_od_matrix.csv")
    sweep = run_demand_sensitivity_poa(links, od, multipliers=(0.8, 1.0, 1.2))
    assert len(sweep) == 3
    assert all(p.poa >= 0.999 for p in sweep)

    braess = demo_braess_paradox(4000.0)
    assert braess.ue_time_with_bridge_min > braess.ue_time_without_bridge_min
    assert braess.so_time_with_bridge_min == braess.ue_time_without_bridge_min


def test_ch03_cordon_and_dndp():
    links = pd.read_csv(DATA_DIR / "veridia_road_links.csv")
    od = pd.read_csv(DATA_DIR / "veridia_od_matrix.csv")
    cands = pd.read_csv(DATA_DIR / "veridia_upgrade_candidates.csv")

    cordon = evaluate_cordon_toll(links, od, cordon_link_ids=["L06", "L07"], toll_levels_dollar=(0.0, 2.0, 4.0))
    assert len(cordon.curve) == 3

    dndp = solve_budgeted_dndp_portfolio(links, od, cands, budget_dollar=4_000_000.0)
    assert dndp.optimal_capex_dollar <= 4_000_000.0
    assert dndp.optimal_vht_saved >= dndp.greedy_vht_saved - 1e-3


def test_ch04_maxband_sweep():
    sigs = pd.read_csv(DATA_DIR / "veridia_civic_signals.csv")
    grid = sweep_maxband_cycle_speed(sigs, cycles_s=(80.0, 90.0), speeds_kmh=(45.0, 50.0))
    assert len(grid) == 4
    assert all(p.total_band_s > 0.0 for p in grid)


def test_ch05_mpc_closed_loop():
    arrivals = [[0.14, 0.12]] * 3 + [[0.28, 0.11]] * 4 + [[0.15, 0.12]] * 3
    sim = simulate_intersection_mpc_horizon(
        initial_queues_veh=[6.0, 4.0],
        max_queues_veh=[18.0, 18.0],
        arrival_profile_vps=arrivals,
        sat_flows_vps=[0.50, 0.50],
    )
    assert sim.cycles == 10
    assert sim.spillback_cycles_mpc == 0
    assert sim.total_delay_mpc_veh_cycles < sim.total_delay_fixed_veh_cycles


def test_ch06_ev_vrptw():
    cust = pd.read_csv(DATA_DIR / "veridia_ev_customers.csv")
    coords = list(zip(cust["x_km"], cust["y_km"], strict=True))
    n = len(coords)
    dist = [
        [int(round(1250.0 * math.hypot(coords[i][0] - coords[j][0], coords[i][1] - coords[j][1]))) for j in range(n)]
        for i in range(n)
    ]
    tmat = [[int(round(d / 500.0)) for d in row] for row in dist]
    demands = [int(x) for x in cust["demand_pallets"]]
    tw = list(zip(cust["tw_start_min"].astype(int), cust["tw_end_min"].astype(int), strict=True))

    ev = solve_ev_vrptw(dist, tmat, demands, tw, vehicle_capacities=[12, 12, 12, 12], battery_capacity_kwh=55.0)
    assert ev.vehicles_used >= 3
    assert ev.co2_reduction_pct > 50.0


def test_ch07_transit_pareto_and_sqrt():
    lines = pd.read_csv(DATA_DIR / "veridia_transit_lines.csv")
    pareto = sweep_transit_fleet_pareto(lines, fleet_sizes=(35, 42, 50))
    assert len(pareto) >= 2
    base = square_root_frequency_baseline(lines)
    assert base.total_fleet_used > 0


def test_ch08_vehicle_blocking_and_crew():
    trips = pd.read_csv(DATA_DIR / "veridia_trips_timetable.csv")
    duties = pd.read_csv(DATA_DIR / "veridia_crew_duties.csv")
    pieces = [f"P{i}" for i in range(1, 9)]
    dh = {("Midtown", "Southport"): 15, ("Southport", "Harbor"): 12, ("Harbor", "Southport"): 12, ("Harbor", "Midtown"): 14}
    res = solve_vehicle_blocking_and_crew(trips, dh, pieces, duties, max_paid_hours_per_duty=9.0)
    assert res.vehicles_required >= 1
    assert res.crew_result.status in {"OPTIMAL", "FEASIBLE"}
    assert res.crew_result.total_cost_dollar > 0.0


def test_ch09_mrr_bundling_and_budget():
    segs = pd.read_csv(DATA_DIR / "veridia_mrr_segments.csv")
    treats = pd.read_csv(DATA_DIR / "mrr_treatments.csv")
    comp = compare_bundled_vs_unbundled_mrr(segs, treats, annual_budget_dollar=550_000.0, horizon_years=6, min_pci=40.0)
    assert comp.bundled.status.lower() == "optimal"
    sweep = sweep_mrr_budget(segs, treats, budgets_dollar=(450_000.0, 600_000.0), horizon_years=6, min_pci=40.0)
    assert len(sweep) == 2


def test_ch10_workzone_rerouting():
    links = pd.read_csv(DATA_DIR / "veridia_road_links.csv")
    od = pd.read_csv(DATA_DIR / "veridia_od_matrix.csv")
    modes = pd.read_csv(DATA_DIR / "veridia_workzone_modes.csv")
    impacts, pareto = evaluate_workzone_rerouting_impact(
        links, od, modes, conflict_pairs=[("WZ1", "WZ2"), ("WZ2", "WZ5")], detour_weights=(0.0, 1.0, 2.0)
    )
    assert len(impacts) == len(modes)
    assert len(pareto) == 3


def test_ch11_cvar_drt():
    scens = pd.read_csv(DATA_DIR / "veridia_drt_scenarios.csv")
    res = solve_cvar_drt_fleet(scens, risk_weight_lambda=0.5, alpha=0.80)
    assert res.status.lower() == "optimal"
    assert res.cvar_tail_cost_dollar >= res.expected_total_cost_dollar - 1.0
    frontier = sweep_drt_risk_frontier(scens, lambdas=(0.0, 0.5, 1.0))
    assert len(frontier) == 3


def test_ch12_shielded_episode():
    df = pd.read_csv(DATA_DIR / "veridia_ramp_episode.csv")
    res = simulate_shielded_corridor_episode(
        upstream_demand_vph=df["upstream_vph"].tolist(),
        raw_rl_actions_vph=df[["raw_r1_vph", "raw_r2_vph"]].values.tolist(),
        ramp_arrivals_vph=df[["arr_r1_vph", "arr_r2_vph"]].values.tolist(),
        min_rates_vph=[200.0, 200.0],
        max_rates_vph=[1000.0, 1000.0],
        bottleneck_cap_vph=5000.0,
        max_ramp_queues_veh=(35.0, 35.0),
        time_labels=df["time_label"].tolist(),
    )
    assert res.steps == 18
    assert res.shielded_capacity_violations == 0
    assert res.unshielded_capacity_violations > 0
