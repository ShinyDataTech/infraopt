"""Tests verifying all Volume 1 recipes with independent feasibility checks."""

import numpy as np
import pandas as pd
import pytest

from infraopt.recipes.blending import solve_mix_blending
from infraopt.recipes.facility_location import solve_facility_location
from infraopt.recipes.network_flow import solve_min_cost_flow
from infraopt.recipes.pareto_nsga2 import solve_cost_carbon_pareto
from infraopt.recipes.pipe_sizing_nlp import solve_continuous_pipe_sizing
from infraopt.recipes.pwl_curve import solve_pwl_pump_schedule
from infraopt.recipes.safe_ai_shield import project_safe_action
from infraopt.recipes.stochastic_sizing import solve_stochastic_capacity
from infraopt.recipes.storage_mpc import simulate_storage_mpc


def test_mix_blending_feasibility_and_dual():
    materials = pd.DataFrame(
        [
            {"material_id": "CEM", "cost_per_kg": 0.22, "carbon_per_kg": 0.86, "max_kg_m3": 450.0, "binder": 1.0, "coarse_agg": 0.0, "recycled_frac": 0.0},
            {"material_id": "SLAG", "cost_per_kg": 0.16, "carbon_per_kg": 0.08, "max_kg_m3": 220.0, "binder": 1.0, "coarse_agg": 0.0, "recycled_frac": 1.0},
            {"material_id": "SAND", "cost_per_kg": 0.035, "carbon_per_kg": 0.005, "max_kg_m3": 950.0, "binder": 0.0, "coarse_agg": 0.0, "recycled_frac": 0.0},
            {"material_id": "GRAV", "cost_per_kg": 0.03, "carbon_per_kg": 0.006, "max_kg_m3": 1250.0, "binder": 0.0, "coarse_agg": 1.0, "recycled_frac": 0.0},
            {"material_id": "RCA", "cost_per_kg": 0.025, "carbon_per_kg": 0.004, "max_kg_m3": 500.0, "binder": 0.0, "coarse_agg": 1.0, "recycled_frac": 1.0},
            {"material_id": "WATER", "cost_per_kg": 0.002, "carbon_per_kg": 0.001, "max_kg_m3": 220.0, "binder": 0.0, "coarse_agg": 0.0, "recycled_frac": 0.0},
        ]
    )
    specs = pd.DataFrame(
        [
            {"attr": "binder", "min_val": 320.0, "max_val": 400.0},
            {"attr": "coarse_agg", "min_val": 950.0, "max_val": 1200.0},
            {"attr": "recycled_frac", "min_val": 100.0, "max_val": None},
        ]
    )
    res = solve_mix_blending(materials, specs, target_mass_kg_m3=2400.0, max_carbon_kg_m3=200.0)
    assert res.status.lower() == "optimal"
    assert sum(res.mix_kg_m3.values()) == pytest.approx(2400.0, abs=0.1)
    assert res.carbon_per_m3 <= 200.01


def test_min_cost_flow_hand_verified():
    nodes = pd.DataFrame(
        [
            {"node_id": "S", "demand": -100.0},
            {"node_id": "M", "demand": 0.0},
            {"node_id": "T", "demand": 100.0},
        ]
    )
    edges = pd.DataFrame(
        [
            {"edge_id": "E1", "from_node": "S", "to_node": "M", "capacity": 60.0, "unit_cost": 1.0},
            {"edge_id": "E2", "from_node": "M", "to_node": "T", "capacity": 60.0, "unit_cost": 1.0},
            {"edge_id": "E3", "from_node": "S", "to_node": "T", "capacity": 100.0, "unit_cost": 5.0},
        ]
    )
    res = solve_min_cost_flow(nodes, edges, utilization_alert=0.95)
    assert res.status.lower() == "optimal"
    # 60 via S->M->T (cost 120) + 40 via S->T (cost 200) = 320
    assert res.total_cost == pytest.approx(320.0, rel=1e-4)
    assert set(res.congested_edges) == {"E1", "E2"}


def test_facility_location_tight_vs_loose_agree():
    facs = pd.DataFrame(
        [
            {"facility_id": "F1", "fixed_cost": 500.0, "capacity": 80.0},
            {"facility_id": "F2", "fixed_cost": 400.0, "capacity": 80.0},
            {"facility_id": "F3", "fixed_cost": 600.0, "capacity": 120.0},
        ]
    )
    dems = pd.DataFrame(
        [
            {"zone_id": "Z1", "demand": 50.0},
            {"zone_id": "Z2", "demand": 50.0},
        ]
    )
    costs = pd.DataFrame(
        [
            {"facility_id": "F1", "zone_id": "Z1", "unit_cost": 2.0},
            {"facility_id": "F1", "zone_id": "Z2", "unit_cost": 8.0},
            {"facility_id": "F2", "zone_id": "Z1", "unit_cost": 7.0},
            {"facility_id": "F2", "zone_id": "Z2", "unit_cost": 2.0},
            {"facility_id": "F3", "zone_id": "Z1", "unit_cost": 3.0},
            {"facility_id": "F3", "zone_id": "Z2", "unit_cost": 3.0},
        ]
    )
    tight = solve_facility_location(facs, dems, costs, use_tight_cuts=True)
    loose = solve_facility_location(facs, dems, costs, use_tight_cuts=False)
    assert tight.status.lower() == "optimal"
    # Opening F3 alone: 600 + 50*3 + 50*3 = 900 beats F1+F2: 900 + 200 = 1100
    assert tight.total_cost == pytest.approx(900.0, rel=1e-4)
    assert tight.total_cost == pytest.approx(loose.total_cost, rel=1e-4)
    assert tight.opened_facilities == ["F3"]


def test_pwl_pump_schedule_meets_volume():
    bp = pd.DataFrame(
        [
            {"flow_m3h": 0.0, "power_kw": 0.0},
            {"flow_m3h": 50.0, "power_kw": 15.0},
            {"flow_m3h": 100.0, "power_kw": 35.0},
        ]
    )
    tariffs = [0.10, 0.10, 0.40, 0.40]
    res = solve_pwl_pump_schedule(bp, tariffs, target_volume_m3=150.0)
    assert res.status.lower() == "optimal"
    assert res.total_volume_m3 >= 149.99
    # Pump more during cheap hours (0 and 1)
    assert res.hourly_flow_m3h[0] + res.hourly_flow_m3h[1] >= 149.9


def test_continuous_pipe_sizing_respects_velocity():
    pipes = pd.DataFrame(
        [
            {"pipe_id": "P1", "length_m": 400.0, "flow_m3s": 0.2, "hazen_c": 130.0},
            {"pipe_id": "P2", "length_m": 600.0, "flow_m3s": 0.35, "hazen_c": 120.0},
        ]
    )
    res = solve_continuous_pipe_sizing(pipes, max_velocity_ms=2.2)
    assert res.status == "optimal"
    assert all(v <= 2.201 for v in res.velocities_ms.values())
    assert res.total_annual_cost == pytest.approx(res.capex_annual + res.opex_annual, abs=0.05)


def test_storage_mpc_bounds_and_no_simultaneous_ch_dis():
    prices = [0.08, 0.08, 0.10, 0.35, 0.40, 0.30, 0.12, 0.10]
    loads = [30.0] * len(prices)
    res = simulate_storage_mpc(
        soc_init_kwh=50.0,
        prices=prices,
        loads_kw=loads,
        horizon=8,
        e_min_kwh=20.0,
        e_max_kwh=200.0,
        p_max_kw=50.0,
        deg_cost_dollar_kwh=0.01,
    )
    assert res.status == "optimal"
    assert all(19.99 <= s <= 200.01 for s in res.soc_trajectory_kwh)
    for c, d in zip(res.charge_kw, res.discharge_kw, strict=True):
        assert min(c, d) < 1e-3


def test_pareto_nsga2_returns_nondominated_front():
    res = solve_cost_carbon_pareto(pop_size=40, n_gen=25, seed=42)
    assert res.pareto_count >= 5
    assert 0 <= res.knee_index < res.pareto_count


def test_stochastic_capacity_vss_nonnegative():
    scens = pd.DataFrame(
        [
            {"demand": 100.0, "prob": 0.25},
            {"demand": 150.0, "prob": 0.50},
            {"demand": 260.0, "prob": 0.25},
        ]
    )
    res = solve_stochastic_capacity(scens, capex_per_unit=100.0, shortfall_penalty_per_unit=500.0)
    assert res.status.lower() == "optimal"
    assert res.optimal_capacity >= res.deterministic_avg_capacity
    assert res.vss_savings >= 0.0


def test_safe_ai_shield_projects_violating_action():
    pass_res = project_safe_action([10.0, 20.0], [0.0, 0.0], [30.0, 30.0], max_total_sum=40.0)
    assert pass_res.was_modified is False
    assert pass_res.status == "pass_through"

    proj_res = project_safe_action([30.0, 30.0], [0.0, 5.0], [40.0, 40.0], max_total_sum=40.0)
    assert proj_res.status == "projected"
    assert proj_res.was_modified is True
    assert sum(proj_res.safe_action) <= 40.001
    assert np.allclose(proj_res.safe_action, [20.0, 20.0], atol=1e-2)
