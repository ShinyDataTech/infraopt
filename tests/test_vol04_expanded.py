"""Tests for all 12 extended Volume 4 power & renewable energy recipes on VRIA datasets."""

from pathlib import Path

import pandas as pd

from infraopt.power import (
    analyze_congestion_and_n1_dc_opf,
    audit_power_grid,
    compare_microgrid_mpc_vs_rule_based,
    compare_uc_relaxation_and_reserves,
    compare_unmanaged_vs_smart_ev_charging,
    compute_per_unit_network_profile,
    simulate_grid_shield_episode,
    solve_cvar_stochastic_dispatch,
    solve_piecewise_economic_dispatch,
    sweep_bess_degradation_and_size,
    sweep_decarbonization_frontier,
    sweep_dispatch_risk_frontier,
    sweep_grid_renewal_budget_frontier,
    sweep_merit_order_curve,
    sweep_tep_budget_and_congestion,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "datasets" / "vol04"


def test_ch01_audit_and_per_unit_profile():
    buses = pd.read_csv(DATA_DIR / "veridia_power_buses.csv")
    lines = pd.read_csv(DATA_DIR / "veridia_power_lines.csv")
    gens = pd.read_csv(DATA_DIR / "veridia_power_generators.csv")
    _, rep = audit_power_grid(buses, lines, gens)
    assert rep.passed is True
    assert rep.bus_count == 6
    assert rep.in_service_lines == 7
    assert rep.out_of_service_lines == 1

    prof = compute_per_unit_network_profile(buses, lines, gens)
    assert prof.z_base_ohm == 484.0
    assert len(prof.lines) == 7
    assert len(prof.buses) == 6


def test_ch02_piecewise_ed_and_merit_order():
    gens = pd.read_csv(DATA_DIR / "veridia_power_generators.csv")
    segs = pd.read_csv(DATA_DIR / "veridia_ed_piecewise_segments.csv")
    pwl = solve_piecewise_economic_dispatch(segs, total_load_mw=420.0, reserve_req_mw=35.0)
    assert pwl.status.lower() == "optimal"
    assert abs(pwl.total_dispatch_mw - 420.0) < 0.2

    curve = sweep_merit_order_curve(gens, load_levels_mw=(240.0, 300.0, 360.0, 420.0, 480.0))
    assert len(curve) == 5
    assert curve[-1].total_cost_dollar_h > curve[0].total_cost_dollar_h


def test_ch03_dc_opf_congestion_and_n1():
    buses = pd.read_csv(DATA_DIR / "veridia_power_buses.csv")
    lines = pd.read_csv(DATA_DIR / "veridia_power_lines.csv")
    gens = pd.read_csv(DATA_DIR / "veridia_power_generators.csv")
    ana = analyze_congestion_and_n1_dc_opf(buses, lines, gens)
    assert ana.base_result.status.lower() == "optimal"
    assert ana.dc_opf_cost_dollar_h >= ana.unconstrained_ed_cost_dollar_h - 0.1
    assert len(ana.n1_screen) == 7
    assert len(ana.corridor_sweep) == 6


def test_ch04_uc_min_up_down_hydro_and_sweep():
    gens = pd.read_csv(DATA_DIR / "veridia_power_generators.csv")
    prof = pd.read_csv(DATA_DIR / "veridia_load_24h.csv")
    cmp = compare_uc_relaxation_and_reserves(
        gens, prof["load_mw"].tolist(), reserve_req_mw=35.0,
        reserve_sweep_mw=(0.0, 25.0, 45.0),
    )
    assert cmp.milp_full.status.lower() in {"optimal", "feasible"}
    assert cmp.integrality_gap_dollar >= 0.0
    assert len(cmp.reserve_sweep) == 3


def test_ch05_bess_sweeps():
    prof = pd.read_csv(DATA_DIR / "veridia_load_24h.csv")
    rep = sweep_bess_degradation_and_size(
        prof["wholesale_price_dollar_mwh"].tolist(),
        prof["site_load_mw"].tolist(),
        deg_costs_dollar_mwh=(0.0, 8.0, 20.0, 40.0),
        capacities_mwh=(10.0, 20.0, 30.0),
    )
    assert len(rep.degradation_frontier) == 4
    assert len(rep.sizing_frontier) == 3
    assert rep.degradation_frontier[-1].throughput_mwh <= rep.degradation_frontier[0].throughput_mwh + 0.1


def test_ch06_ev_unmanaged_vs_smart():
    vehs = pd.read_csv(DATA_DIR / "veridia_ev_depot_fleet.csv")
    prof = pd.read_csv(DATA_DIR / "veridia_ev_depot_24h.csv")
    cmp = compare_unmanaged_vs_smart_ev_charging(
        vehs, prof["tariff_dollar_kwh"].tolist(), prof["base_load_kw"].tolist(),
        transformer_limit_kw=340.0,
        transformer_caps_kw=(300.0, 340.0, 400.0),
    )
    assert cmp.smart_result.status.lower() == "optimal"
    assert cmp.smart_result.peak_total_kw <= 340.1
    assert cmp.daily_savings_dollar >= 0.0


def test_ch07_microgrid_mpc_vs_rule_based():
    df = pd.read_csv(DATA_DIR / "veridia_microgrid_24h.csv")
    cmp = compare_microgrid_mpc_vs_rule_based(
        soc_init_kwh=100.0,
        actual_loads_kw=df["load_kw"].tolist(),
        actual_pv_kw=df["pv_kw"].tolist(),
        buy_tariffs=df["buy_tariff_dollar_kwh"].tolist(),
        sell_tariffs=df["sell_tariff_dollar_kwh"].tolist(),
        forecast_loads_kw=df["noisy_load_kw"].tolist(),
        forecast_pv_kw=df["noisy_pv_kw"].tolist(),
        horizon=12,
        reserve_levels_kwh=(20.0, 40.0, 60.0),
    )
    assert cmp.mpc_perfect.status == "optimal"
    assert cmp.mpc_perfect.total_net_cost_dollar <= cmp.rule_based_cost_dollar + 0.5
    assert len(cmp.reserve_curve) == 3


def test_ch08_decarbonization_frontier():
    df = pd.read_csv(DATA_DIR / "veridia_capacity_24h.csv")
    pts = sweep_decarbonization_frontier(
        df["demand_mw"].tolist(),
        df["solar_cf"].tolist(),
        df["wind_cf"].tolist(),
        carbon_caps_kg_mwh=(200.0, 100.0, 50.0, 0.0),
    )
    assert len(pts) == 4
    assert all(p.status.lower() == "optimal" for p in pts)
    assert pts[-1].total_annual_cost_dollar >= pts[0].total_annual_cost_dollar - 1.0


def test_ch09_tep_frontier():
    buses = pd.read_csv(DATA_DIR / "veridia_power_buses.csv")
    lines = pd.read_csv(DATA_DIR / "veridia_power_lines.csv")
    cands = pd.read_csv(DATA_DIR / "veridia_candidate_lines.csv")
    gens = pd.read_csv(DATA_DIR / "veridia_power_generators.csv")
    rep = sweep_tep_budget_and_congestion(
        buses, lines, cands, gens,
        max_capex_budgets_dollar=(0.0, 1_500_000.0, 3_500_000.0),
    )
    assert rep.optimal_tep.status.lower() in {"optimal", "feasible"}
    assert len(rep.budget_frontier) == 3


def test_ch10_grid_renewal_frontier():
    assets = pd.read_csv(DATA_DIR / "veridia_grid_assets.csv")
    pts = sweep_grid_renewal_budget_frontier(
        assets, annual_budgets_dollar=(600_000.0, 900_000.0, 1_400_000.0), horizon_years=10
    )
    assert len(pts) == 3
    assert pts[-1].risk_reduction_pct >= pts[0].risk_reduction_pct - 0.1


def test_ch11_cvar_stochastic_dispatch():
    gens = pd.read_csv(DATA_DIR / "veridia_power_generators.csv")
    scens = pd.read_csv(DATA_DIR / "veridia_renewable_scenarios.csv")
    cvar = solve_cvar_stochastic_dispatch(gens, scens, load_mw=420.0, alpha=0.80, risk_weight=0.5)
    assert cvar.status.lower() == "optimal"
    assert cvar.cvar_cost_dollar_h >= cvar.expected_cost_dollar_h - 0.5

    frontier = sweep_dispatch_risk_frontier(gens, scens, load_mw=420.0, risk_weights=(0.0, 0.5, 1.0))
    assert len(frontier) == 3
    assert frontier[-1].cvar_cost_dollar_h <= frontier[0].cvar_cost_dollar_h + 0.5


def test_ch12_shield_episode():
    df = pd.read_csv(DATA_DIR / "veridia_rl_grid_episode_24h.csv")
    ep = simulate_grid_shield_episode(
        df["raw_inv1_mw"].tolist(),
        df["raw_inv2_mw"].tolist(),
        df["load_mw"].tolist(),
        df["pv_mw"].tolist(),
        df["price_dollar_mwh"].tolist(),
    )
    assert ep.total_hours == 24
    assert ep.raw_violations_prevented > 0
    assert ep.min_soc_mwh >= 1.99
    assert ep.max_soc_mwh <= 20.01
    assert ep.max_safe_export_mw <= 10.01
    assert ep.max_safe_import_mw <= 14.51
