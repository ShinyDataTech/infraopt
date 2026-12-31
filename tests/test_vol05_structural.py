"""Tests verifying all 12 Volume 5 structural & building systems recipes."""

import numpy as np
import pandas as pd

from infraopt.structural.recipes.cost_carbon_pareto import solve_structural_cost_carbon_pareto
from infraopt.structural.recipes.envelope_retrofit import solve_envelope_retrofit_portfolio
from infraopt.structural.recipes.frame_audit import audit_2d_truss
from infraopt.structural.recipes.heat_pump_storage import solve_heat_pump_storage
from infraopt.structural.recipes.hvac_mpc import simulate_hvac_mpc
from infraopt.structural.recipes.rc_beam_nlp import solve_rc_beam_sizing
from infraopt.structural.recipes.rc_calibration import calibrate_1r1c_zone, simulate_1r1c
from infraopt.structural.recipes.safe_building_shield import project_safe_hvac_control
from infraopt.structural.recipes.seismic_retrofit import solve_seismic_retrofit_portfolio
from infraopt.structural.recipes.steel_catalog_milp import solve_steel_catalog_milp
from infraopt.structural.recipes.stochastic_weather import solve_stochastic_building_dispatch
from infraopt.structural.recipes.truss_sizing_lp import solve_truss_sizing_lp


def _truss_frames():
    nodes = pd.DataFrame(
        [
            {"node_id": "N1", "x_m": 0.0, "y_m": 0.0, "fix_x": True, "fix_y": True, "fx_kn": 0.0, "fy_kn": 0.0},
            {"node_id": "N2", "x_m": 4.0, "y_m": 0.0, "fix_x": False, "fix_y": False, "fx_kn": 0.0, "fy_kn": -80.0},
            {"node_id": "N3", "x_m": 8.0, "y_m": 0.0, "fix_x": False, "fix_y": True, "fx_kn": 0.0, "fy_kn": 0.0},
            {"node_id": "N4", "x_m": 2.0, "y_m": 3.0, "fix_x": False, "fix_y": False, "fx_kn": 0.0, "fy_kn": 0.0},
            {"node_id": "N5", "x_m": 6.0, "y_m": 3.0, "fix_x": False, "fix_y": False, "fx_kn": 0.0, "fy_kn": 0.0},
        ]
    )
    members = pd.DataFrame(
        [
            {"member_id": "M1", "from_node": "N1", "to_node": "N2", "area_mm2": 1000.0, "e_mpa": 200_000.0},
            {"member_id": "M2", "from_node": "N2", "to_node": "N3", "area_mm2": 1000.0, "e_mpa": 200_000.0},
            {"member_id": "M3", "from_node": "N1", "to_node": "N4", "area_mm2": 1000.0, "e_mpa": 200_000.0},
            {"member_id": "M4", "from_node": "N4", "to_node": "N2", "area_mm2": 1000.0, "e_mpa": 200_000.0},
            {"member_id": "M5", "from_node": "N4", "to_node": "N5", "area_mm2": 1000.0, "e_mpa": 200_000.0},
            {"member_id": "M6", "from_node": "N5", "to_node": "N2", "area_mm2": 1000.0, "e_mpa": 200_000.0},
            {"member_id": "M7", "from_node": "N5", "to_node": "N3", "area_mm2": 1000.0, "e_mpa": 200_000.0},
        ]
    )
    return nodes, members


def test_truss_audit_lp_and_steel_catalog():
    nodes, members = _truss_frames()
    _, rep = audit_2d_truss(nodes, members)
    assert rep.passed is True
    assert rep.stability_class == "statically_determinate"

    lp_res = solve_truss_sizing_lp(nodes, members)
    assert lp_res.status == "optimal"
    assert lp_res.total_mass_kg > 0.0
    assert all(u <= 100.1 for u in lp_res.member_utilization_pct.values())

    cat = pd.DataFrame(
        [
            {"section_id": "SHS50x3", "area_mm2": 540.0, "mass_kg_per_m": 4.24, "i_min_mm4": 200_000.0},
            {"section_id": "SHS75x4", "area_mm2": 1110.0, "mass_kg_per_m": 8.71, "i_min_mm4": 920_000.0},
            {"section_id": "SHS100x5", "area_mm2": 1870.0, "mass_kg_per_m": 14.7, "i_min_mm4": 2_760_000.0},
            {"section_id": "SHS125x6", "area_mm2": 2770.0, "mass_kg_per_m": 21.7, "i_min_mm4": 6_420_000.0},
        ]
    )
    milp_res = solve_steel_catalog_milp(nodes, members, cat)
    assert milp_res.status.lower() == "optimal"
    assert all(p.utilization_pct <= 100.1 for p in milp_res.plans)


def test_rc_beam_pareto_and_seismic():
    beam = solve_rc_beam_sizing(factored_moment_knm=280.0, carbon_weight=0.5)
    assert beam.status == "optimal"
    assert beam.capacity_knm >= 279.5

    pareto = solve_structural_cost_carbon_pareto(pop_size=40, n_gen=20, seed=42)
    assert pareto.status == "optimal_pareto"
    assert pareto.pareto_count >= 5

    bldgs = pd.DataFrame(
        [
            {"building_id": "BLD1", "nbs_pct": 25.0, "annual_risk_cost_nzd": 190_000.0, "retrofit_cost_nzd": 620_000.0, "deadline_year": 3},
            {"building_id": "BLD2", "nbs_pct": 30.0, "annual_risk_cost_nzd": 140_000.0, "retrofit_cost_nzd": 480_000.0, "deadline_year": None},
        ]
    )
    seis = solve_seismic_retrofit_portfolio(bldgs, annual_budget_nzd=700_000.0, horizon_years=6)
    assert seis.status.lower() == "optimal"
    assert any(item.building_id == "BLD1" and item.year <= 3 for item in seis.schedule)


def test_thermal_calibration_hvac_mpc_and_hp():
    t_out = np.array([12.0, 14.0, 18.0, 23.0, 26.0, 24.0, 20.0, 16.0])
    q_sol = np.array([0.0, 2.0, 6.0, 12.0, 10.0, 4.0, 0.0, 0.0])
    q_int = np.array([2.0, 2.0, 8.0, 10.0, 10.0, 6.0, 2.0, 2.0])
    q_hvac = np.array([0.0, -5.0, -10.0, -15.0, -12.0, -4.0, 0.0, 0.0])
    y_true = simulate_1r1c(21.0, t_out, q_sol, q_int, q_hvac, r_eff=1.2, c_eff=35.0, solar_factor=0.3)

    cal = calibrate_1r1c_zone(y_true.tolist(), t_out.tolist(), q_sol.tolist(), q_int.tolist(), q_hvac.tolist())
    assert cal.train_rmse_c < 0.2

    mpc = simulate_hvac_mpc(
        t_init_c=22.0,
        t_out_c=t_out.tolist(),
        q_sol_kw=q_sol.tolist(),
        q_int_kw=q_int.tolist(),
        tariffs=[0.10, 0.12, 0.20, 0.38, 0.40, 0.30, 0.15, 0.10],
        t_min_c=[20.0] * 8,
        t_max_c=[24.0] * 8,
        horizon=6,
    )
    assert mpc.status == "optimal"

    hp = solve_heat_pump_storage(
        thermal_load_kw=[40.0, 35.0, 60.0, 75.0, 50.0, 35.0],
        base_elec_load_kw=[20.0] * 6,
        tariff_nzd_kwh=[0.10, 0.10, 0.32, 0.36, 0.15, 0.10],
        cop_profile=[3.0, 3.1, 3.4, 3.6, 3.3, 3.0],
    )
    assert hp.status.lower() == "optimal"
    assert hp.tank_energy_kwh_th[-1] >= hp.tank_energy_kwh_th[0] - 0.1


def test_envelope_stochastic_weather_and_shield():
    measures = pd.DataFrame(
        [
            {"measure_id": "M1", "building_id": "A", "category": "LED", "capex_nzd": 45_000.0, "annual_savings_nzd": 18_000.0, "annual_co2_t_saved": 12.0, "excl_group": None},
            {"measure_id": "M2", "building_id": "A", "category": "Glazing", "capex_nzd": 140_000.0, "annual_savings_nzd": 26_000.0, "annual_co2_t_saved": 22.0, "excl_group": "A_glaze"},
            {"measure_id": "M3", "building_id": "A", "category": "Glazing", "capex_nzd": 220_000.0, "annual_savings_nzd": 34_000.0, "annual_co2_t_saved": 34.0, "excl_group": "A_glaze"},
        ]
    )
    env = solve_envelope_retrofit_portfolio(measures, capital_budget_nzd=300_000.0)
    assert env.status.lower() == "optimal"
    glaze_selected = [m for m in env.selected_measures if m.category == "Glazing"]
    assert len(glaze_selected) <= 1

    scens = pd.DataFrame(
        [
            {"prob": 0.45, "thermal_demand_kwh": 180.0},
            {"prob": 0.30, "thermal_demand_kwh": 360.0},
            {"prob": 0.25, "thermal_demand_kwh": 440.0},
        ]
    )
    wx = solve_stochastic_building_dispatch(scens)
    assert wx.status.lower() == "optimal"
    assert wx.vss_savings_nzd >= 0.0

    sh = project_safe_hvac_control([80.0, 70.0], [10.0, 10.0], [100.0, 100.0], base_load_kw=120.0, switchboard_limit_kw=220.0)
    assert sh.was_modified is True
    assert sh.total_site_kw <= 220.1
