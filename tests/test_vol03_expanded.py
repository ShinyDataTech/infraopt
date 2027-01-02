"""Tests for expanded Volume 3 water & wastewater recipes and VRIA datasets."""

from pathlib import Path

import pandas as pd

from infraopt.water import (
    audit_water_network,
    compare_flat_vs_tou_pumping,
    compare_tank_mpc_vs_rule_based,
    compare_wwtp_with_and_without_chp,
    compute_hydraulic_profile,
    simulate_pressure_shield_episode,
    solve_continuous_pipe_sizing,
    solve_cvar_water_supply,
    solve_multi_storm_detention,
    sweep_outflow_cap_pareto,
    sweep_pipe_headloss_pareto,
    sweep_prv_leakage_curve,
    sweep_renewal_budget_frontier,
    sweep_sensor_budget_curve,
    sweep_supply_risk_frontier,
    sweep_vsd_demand_charge,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "datasets" / "vol03"


def _prv_upstream_map() -> dict[str, list[str]]:
    return {
        "Z1": ["PRV1", "PRV2"],
        "Z2": ["PRV1", "PRV2"],
        "Z3": ["PRV1", "PRV3"],
        "Z4": ["PRV1", "PRV3", "PRV5"],
        "Z5": ["PRV1", "PRV3", "PRV4"],
        "Z6": ["PRV1", "PRV3", "PRV4", "PRV5"],
    }


def _sensor_cov_map() -> dict[str, list[str]]:
    df = pd.read_csv(DATA_DIR / "veridia_sensor_coverage.csv")
    return {str(r.event_id): str(r.covered_sites).split("|") for r in df.itertuples(index=False)}


def test_ch01_audit_and_hgl_profile():
    junc = pd.read_csv(DATA_DIR / "veridia_water_junctions.csv")
    pipes = pd.read_csv(DATA_DIR / "veridia_water_pipes.csv")
    _, rep = audit_water_network(junc, pipes)
    assert rep.passed is True
    assert rep.source_count == 1

    prof = compute_hydraulic_profile(junc, pipes)
    assert len(prof.nodes) == len(junc)
    assert prof.total_head_loss_m > 0.0
    assert prof.max_pressure_m > prof.min_pressure_m


def test_ch02_continuous_nlp_and_headloss_pareto():
    pipes = pd.read_csv(DATA_DIR / "veridia_water_pipes.csv")
    cat = pd.read_csv(DATA_DIR / "veridia_dn_catalog.csv")
    nlp = solve_continuous_pipe_sizing(pipes, max_total_head_loss_m=40.0)
    assert nlp.status == "optimal"
    assert nlp.total_head_loss_m <= 40.05

    pareto = sweep_pipe_headloss_pareto(pipes, cat, head_loss_caps_m=(12.0, 20.0, 35.0, 50.0))
    assert len(pareto) >= 3
    assert all(p.status.lower() == "optimal" for p in pareto)


def test_ch03_prv_sweep_and_favad():
    zones = pd.read_csv(DATA_DIR / "veridia_prv_zones.csv")
    prvs = pd.read_csv(DATA_DIR / "veridia_prv_candidates.csv")
    curve = sweep_prv_leakage_curve(zones, prvs, _prv_upstream_map(), max_prvs_list=(0, 1, 2, 3, 4))
    assert len(curve) == 5
    assert curve[-1].avg_pressure_after_m < curve[0].avg_pressure_after_m
    assert curve[-1].favad_leak_cost_after_dollar < curve[0].favad_leak_cost_after_dollar


def test_ch04_tou_vs_flat_and_startup_sweep():
    pumps = pd.read_csv(DATA_DIR / "veridia_pumps_24h.csv")
    prof = pd.read_csv(DATA_DIR / "veridia_tou_profile_24h.csv")
    cmp = compare_flat_vs_tou_pumping(
        pumps, prof["tariff_dollar_kwh"].tolist(), prof["demand_m3h"].tolist(),
        v_init_m3=700.0, v_min_m3=250.0, v_max_m3=1800.0,
    )
    assert cmp.tou_result.status.lower() == "optimal"
    assert cmp.daily_savings_dollar >= 0.0
    assert len(cmp.startup_sweep) == 4


def test_ch05_vsd_demand_charge_sweep():
    curve = pd.read_csv(DATA_DIR / "veridia_vsd_curve.csv")
    prof = pd.read_csv(DATA_DIR / "veridia_tou_profile_24h.csv")
    sweep = sweep_vsd_demand_charge(
        curve, prof["tariff_dollar_kwh"].tolist(), prof["demand_m3h"].tolist(),
        v_init_m3=700.0, v_min_m3=250.0, v_max_m3=1800.0,
        demand_charges_dollar_kw_day=(0.0, 0.5, 1.0, 1.5),
    )
    assert len(sweep) == 4
    assert all(p.status.lower() == "optimal" for p in sweep)
    assert sweep[-1].peak_power_kw <= sweep[0].peak_power_kw + 0.5


def test_ch06_tank_mpc_vs_rule_based():
    prof = pd.read_csv(DATA_DIR / "veridia_tou_profile_24h.csv")
    cmp = compare_tank_mpc_vs_rule_based(
        v_init_m3=700.0, tariffs=prof["tariff_dollar_kwh"].tolist(),
        actual_demands_m3h=prof["demand_m3h"].tolist(),
        v_min_m3=250.0, v_max_m3=1600.0, v_target_m3=700.0, q_max_m3h=240.0,
    )
    assert cmp.mpc_perfect.status == "optimal"
    assert cmp.mpc_perfect.total_energy_cost_dollar <= cmp.rule_based_cost_dollar + 0.5
    assert cmp.mpc_perfect.min_tank_volume_m3 >= 249.5


def test_ch07_sensor_budget_and_redundancy():
    events = pd.read_csv(DATA_DIR / "veridia_sensor_events.csv")
    sites = pd.read_csv(DATA_DIR / "veridia_sensor_sites.csv")
    curve = sweep_sensor_budget_curve(
        events, sites, _sensor_cov_map(), budgets_dollar=(25_000.0, 50_000.0, 80_000.0, 120_000.0)
    )
    assert len(curve) == 4
    assert curve[-1].coverage_pct >= curve[0].coverage_pct
    assert curve[-1].n1_redundant_pct > 0.0


def test_ch08_multi_storm_detention_and_pareto():
    df = pd.read_csv(DATA_DIR / "veridia_design_storms.csv")
    storms = {
        "10yr": df["storm_10yr_m3s"].tolist(),
        "50yr": df["storm_50yr_m3s"].tolist(),
        "100yr": df["storm_100yr_m3s"].tolist(),
    }
    res = solve_multi_storm_detention(storms, max_outflow_cap_m3s=1.8, max_depth_m=2.5)
    assert res.status == "optimal"
    assert res.governing_peak_outflow_m3s <= 1.85
    pareto = sweep_outflow_cap_pareto(storms, outflow_caps_m3s=(1.5, 2.0, 2.6))
    assert len(pareto) == 3


def test_ch09_wwtp_chp_comparison():
    df = pd.read_csv(DATA_DIR / "veridia_wwtp_24h.csv")
    cmp = compare_wwtp_with_and_without_chp(
        df["tariff_dollar_kwh"].tolist(),
        df["oxygen_req_kg_h"].tolist(),
        df["base_load_kw"].tolist(),
        df["biogas_prod_m3_h"].tolist(),
        storage_sizes_m3=(600.0, 1200.0, 1800.0),
    )
    assert cmp.with_chp.status.lower() == "optimal"
    assert cmp.daily_savings_dollar > 0.0
    assert cmp.co2_avoided_kg_day > 0.0


def test_ch10_main_renewal_frontier():
    mains = pd.read_csv(DATA_DIR / "veridia_renewal_mains.csv")
    pts = sweep_renewal_budget_frontier(mains, budgets_dollar=(300_000.0, 450_000.0, 600_000.0), horizon_years=8)
    assert len(pts) == 3
    assert all(p.status.lower() == "optimal" for p in pts)
    assert pts[-1].risk_reduction_pct >= pts[0].risk_reduction_pct


def test_ch11_cvar_water_supply():
    sources = pd.read_csv(DATA_DIR / "veridia_water_sources.csv")
    scens = pd.read_csv(DATA_DIR / "veridia_supply_scenarios.csv")
    res = solve_cvar_water_supply(sources, scens, risk_weight_lambda=0.5, alpha=0.80)
    assert res.status.lower() == "optimal"
    assert res.cvar_tail_cost_dollar >= res.expected_total_cost_dollar - 1.0
    frontier = sweep_supply_risk_frontier(sources, scens, lambdas=(0.0, 0.5, 1.0))
    assert len(frontier) == 3


def test_ch12_pressure_shield_episode():
    df = pd.read_csv(DATA_DIR / "veridia_rl_pump_episode_24h.csv")
    res = simulate_pressure_shield_episode(
        demands_m3h=df["demand_m3h"].tolist(),
        raw_rl_flows_m3h=df[["raw_p1_m3h", "raw_p2_m3h"]].values.tolist(),
        min_pump_m3h=[15.0, 15.0],
        max_pump_m3h=[115.0, 115.0],
        v_init_m3=550.0,
        v_min_m3=250.0,
        v_max_m3=1100.0,
        time_labels=df["time_label"].tolist(),
    )
    assert res.hours == 24
    assert res.shielded_pressure_violations == 0
    assert res.shielded_tank_violations == 0
    assert res.unshielded_pressure_violations > 0
