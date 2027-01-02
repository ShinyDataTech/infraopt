"""Tests for all 12 extended Volume 5 structural & building recipes on VRIA datasets."""

from pathlib import Path

import pandas as pd

from infraopt.structural import (
    audit_2d_truss,
    compare_continuous_vs_discrete_steel,
    compare_hvac_mpc_vs_thermostat,
    compare_structural_grid_systems,
    compute_truss_stiffness_and_reactions,
    simulate_building_shield_episode,
    solve_cvar_building_dispatch,
    sweep_envelope_budget_and_carbon_pareto,
    sweep_heat_pump_tank_and_demand_charge,
    sweep_rc_beam_cost_carbon,
    sweep_seismic_budget_frontier,
    sweep_truss_stress_and_depth,
    sweep_weather_risk_frontier,
    validate_1r1c_and_precool_sensitivity,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "datasets" / "vol05"


def test_ch01_audit_and_stiffness():
    nodes = pd.read_csv(DATA_DIR / "veridia_truss_nodes.csv")
    mems = pd.read_csv(DATA_DIR / "veridia_truss_members.csv")
    _, rep = audit_2d_truss(nodes, mems)
    assert rep.passed is True
    assert rep.maxwell_index == 0

    ana = compute_truss_stiffness_and_reactions(nodes, mems)
    assert ana.status == "ok"
    assert abs(ana.eq_residual_x_kn) < 0.01
    assert abs(ana.eq_residual_y_kn) < 0.01
    assert ana.max_deflection_mm > 0.0


def test_ch02_truss_sweeps():
    nodes = pd.read_csv(DATA_DIR / "veridia_truss_nodes.csv")
    mems = pd.read_csv(DATA_DIR / "veridia_truss_members.csv")
    rep = sweep_truss_stress_and_depth(nodes, mems)
    assert len(rep.stress_sweep) == 5
    assert rep.stress_sweep[-1].total_mass_kg < rep.stress_sweep[0].total_mass_kg
    assert len(rep.depth_sweep) == 7


def test_ch03_steel_comparison():
    nodes = pd.read_csv(DATA_DIR / "veridia_truss_nodes.csv")
    mems = pd.read_csv(DATA_DIR / "veridia_truss_members.csv")
    cat = pd.read_csv(DATA_DIR / "veridia_steel_catalog.csv")
    cmp = compare_continuous_vs_discrete_steel(nodes, mems, cat)
    assert cmp.discrete_yield_only.status.lower() == "optimal"
    assert cmp.discrete_buckling.status.lower() == "optimal"
    assert cmp.discrete_grouped.status.lower() == "optimal"
    assert cmp.discrete_buckling.total_mass_kg >= cmp.discrete_yield_only.total_mass_kg - 0.1


def test_ch04_rc_beam_sweep():
    rep = sweep_rc_beam_cost_carbon(factored_moment_knm=280.0)
    assert len(rep.weight_sweep) == 6
    assert len(rep.scm_comparison) == 3
    assert rep.scm_comparison[-1].carbon_kgco2e_per_m < rep.scm_comparison[0].carbon_kgco2e_per_m


def test_ch05_grid_systems():
    rep = compare_structural_grid_systems(pop_size=40, n_gen=20, seed=42)
    assert rep.pareto.pareto_count >= 5
    assert len(rep.archetypes) == 4


def test_ch06_seismic_frontier():
    bldgs = pd.read_csv(DATA_DIR / "veridia_seismic_buildings.csv")
    pts = sweep_seismic_budget_frontier(bldgs, annual_budgets_dollar=(1_200_000, 1_500_000, 2_000_000))
    assert len(pts) == 3
    assert pts[-1].risk_reduction_pct >= pts[0].risk_reduction_pct - 0.1


def test_ch07_rc_validation():
    df = pd.read_csv(DATA_DIR / "veridia_rc_telemetry_24h.csv")
    rep = validate_1r1c_and_precool_sensitivity(
        df["t_measured_c"].tolist(), df["t_out_c"].tolist(),
        df["q_sol_kw"].tolist(), df["q_int_kw"].tolist(), df["q_hvac_kw"].tolist(),
    )
    assert rep.full_fit.train_rmse_c < 0.25
    assert rep.holdout_test_rmse_c < 0.5
    assert len(rep.mass_curves) == 3


def test_ch08_hvac_mpc_vs_thermostat():
    df = pd.read_csv(DATA_DIR / "veridia_hvac_mpc_24h.csv")
    cmp = compare_hvac_mpc_vs_thermostat(
        21.0, df["t_out_c"].tolist(), df["q_sol_kw"].tolist(), df["q_int_kw"].tolist(),
        df["tariff_dollar_kwh"].tolist(), df["t_min_c"].tolist(), df["t_max_c"].tolist(),
        df["noisy_t_out_c"].tolist(), df["noisy_q_sol_kw"].tolist(),
        horizon=12, band_half_widths_c=(0.5, 1.5, 2.5),
    )
    assert cmp.mpc_perfect.status == "optimal"
    assert cmp.mpc_perfect.total_energy_cost_dollar <= cmp.thermostat_cost_dollar + 0.1
    assert len(cmp.band_sweep) == 3


def test_ch09_hp_sweeps():
    df = pd.read_csv(DATA_DIR / "veridia_hp_buffer_24h.csv")
    rep = sweep_heat_pump_tank_and_demand_charge(
        df["thermal_load_kw"].tolist(), df["base_elec_load_kw"].tolist(),
        df["tariff_dollar_kwh"].tolist(), df["cop"].tolist(),
        tank_sizes_kwh_th=(150.0, 350.0, 500.0), demand_charges=(0.0, 0.55, 1.10),
    )
    assert len(rep.tank_sweep) == 3
    assert len(rep.demand_sweep) == 3
    assert rep.demand_sweep[-1].peak_site_kw <= rep.demand_sweep[0].peak_site_kw + 0.5


def test_ch10_envelope_frontier():
    df = pd.read_csv(DATA_DIR / "veridia_envelope_measures.csv")
    pts = sweep_envelope_budget_and_carbon_pareto(df, budgets_dollar=(300_000, 600_000, 900_000))
    assert len(pts) == 3
    assert pts[-1].total_annual_savings_dollar >= pts[0].total_annual_savings_dollar


def test_ch11_cvar_weather():
    df = pd.read_csv(DATA_DIR / "veridia_weather_scenarios.csv")
    cvar = solve_cvar_building_dispatch(df, alpha=0.80, risk_weight=0.5)
    assert cvar.status.lower() == "optimal"
    assert cvar.cvar_cost_dollar >= cvar.expected_cost_dollar - 0.1
    fr = sweep_weather_risk_frontier(df, risk_weights=(0.0, 0.5, 1.0))
    assert len(fr) == 3


def test_ch12_building_shield_episode():
    df = pd.read_csv(DATA_DIR / "veridia_rl_hvac_episode_24h.csv")
    ep = simulate_building_shield_episode(
        df["raw_hvac1_kw"].tolist(), df["raw_hvac2_kw"].tolist(),
        df["base_load_kw"].tolist(), df["t_out_c"].tolist(),
        df["q_sol_kw"].tolist(), df["q_int_kw"].tolist(),
        df["tariff_dollar_kwh"].tolist(), switchboard_limit_kw=260.0,
    )
    assert ep.total_hours == 24
    assert ep.breaker_violations_prevented > 0
    assert ep.max_safe_site_kw <= 260.01
