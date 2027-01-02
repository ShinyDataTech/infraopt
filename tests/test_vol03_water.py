"""Tests verifying all 12 Volume 3 water & wastewater recipes."""

import math

import pandas as pd
import pytest

from infraopt.water.recipes.detention_sizing import solve_detention_basin_sizing
from infraopt.water.recipes.main_renewal import solve_water_main_renewal
from infraopt.water.recipes.network_audit import audit_water_network
from infraopt.water.recipes.pipe_sizing_milp import solve_discrete_pipe_sizing
from infraopt.water.recipes.prv_placement import solve_prv_placement
from infraopt.water.recipes.pump_scheduling_tou import solve_fixed_pump_tou_schedule
from infraopt.water.recipes.safe_pressure_shield import project_safe_pump_flows
from infraopt.water.recipes.sensor_placement import solve_sensor_placement_mclp
from infraopt.water.recipes.stochastic_supply import solve_stochastic_water_supply
from infraopt.water.recipes.tank_mpc import simulate_tank_mpc
from infraopt.water.recipes.vsd_peak_shaving import solve_vsd_peak_shaving
from infraopt.water.recipes.wwtp_energy import solve_wwtp_energy_dispatch


def test_water_audit_and_discrete_pipe_sizing():
    junc = pd.DataFrame(
        [
            {"node_id": "R1", "node_type": "reservoir", "elevation_m": 110.0, "base_demand_m3s": 0.0},
            {"node_id": "J1", "node_type": "junction", "elevation_m": 82.0, "base_demand_m3s": 0.04},
            {"node_id": "J2", "node_type": "junction", "elevation_m": 78.0, "base_demand_m3s": 0.05},
        ]
    )
    pipes = pd.DataFrame(
        [
            {"pipe_id": "P1", "from_node": "R1", "to_node": "J1", "length_m": 600.0, "diameter_m": 0.35, "hazen_c": 130.0, "status": "open", "flow_m3s": 0.09},
            {"pipe_id": "P2", "from_node": "J1", "to_node": "J2", "length_m": 450.0, "diameter_m": 0.25, "hazen_c": 130.0, "status": "open", "flow_m3s": 0.05},
        ]
    )
    _, rep = audit_water_network(junc, pipes)
    assert rep.passed is True

    cat = pd.DataFrame(
        [
            {"dn_label": "DN200", "diameter_m": 0.19, "hazen_c": 135.0, "annual_cost_per_m_dollar": 45.0},
            {"dn_label": "DN250", "diameter_m": 0.24, "hazen_c": 135.0, "annual_cost_per_m_dollar": 62.0},
            {"dn_label": "DN300", "diameter_m": 0.29, "hazen_c": 135.0, "annual_cost_per_m_dollar": 84.0},
            {"dn_label": "DN400", "diameter_m": 0.38, "hazen_c": 135.0, "annual_cost_per_m_dollar": 128.0},
        ]
    )
    res = solve_discrete_pipe_sizing(pipes, cat, max_velocity_ms=2.5, max_total_head_loss_m=40.0)
    assert res.status.lower() == "optimal"
    assert all(s.velocity_ms <= 2.501 for s in res.selections)


def test_prv_and_pumping_recipes():
    zones = pd.DataFrame(
        [
            {"zone_id": "Z1", "base_pressure_m": 62.0, "min_pressure_m": 30.0, "leak_cost_per_m_yr_dollar": 2200.0},
            {"zone_id": "Z2", "base_pressure_m": 58.0, "min_pressure_m": 28.0, "leak_cost_per_m_yr_dollar": 1900.0},
        ]
    )
    prvs = pd.DataFrame([{"prv_id": "PRV1", "annual_capex_dollar": 14_000.0, "max_drop_m": 30.0}])
    prv_res = solve_prv_placement(zones, prvs, {"Z1": ["PRV1"], "Z2": ["PRV1"]})
    assert prv_res.status.lower() == "optimal"
    assert prv_res.avg_pressure_after_m < prv_res.avg_pressure_before_m

    pumps = pd.DataFrame([{"pump_id": "PMP1", "flow_m3h": 120.0, "power_kw": 48.0}])
    tariffs = [0.10, 0.10, 0.35, 0.35, 0.12, 0.12]
    demands = [40.0] * 6
    tou = solve_fixed_pump_tou_schedule(pumps, tariffs, demands, v_init_m3=300.0, v_min_m3=150.0, v_max_m3=800.0)
    assert tou.status.lower() == "optimal"
    assert tou.tank_volume_m3[-1] >= 299.9

    curve = pd.DataFrame(
        [
            {"flow_m3h": 0.0, "power_kw": 0.0},
            {"flow_m3h": 60.0, "power_kw": 16.0},
            {"flow_m3h": 120.0, "power_kw": 42.0},
        ]
    )
    vsd = solve_vsd_peak_shaving(curve, tariffs, demands, v_init_m3=300.0, v_min_m3=150.0, v_max_m3=800.0)
    assert vsd.status.lower() == "optimal"
    assert vsd.peak_power_kw > 0.0


def test_tank_mpc_sensors_and_detention():
    tariffs = [0.10, 0.10, 0.35, 0.35, 0.12, 0.12]
    demands = [60.0] * 6
    mpc = simulate_tank_mpc(v_init_m3=600.0, tariffs=tariffs, actual_demands_m3h=demands, horizon=6)
    assert mpc.status == "optimal"
    assert mpc.min_tank_volume_m3 >= 199.0

    events = pd.DataFrame(
        [
            {"event_id": "E1", "risk_weight": 10.0},
            {"event_id": "E2", "risk_weight": 20.0},
            {"event_id": "E3", "risk_weight": 15.0},
        ]
    )
    sites = pd.DataFrame(
        [
            {"site_id": "S1", "install_cost_dollar": 20_000.0},
            {"site_id": "S2", "install_cost_dollar": 25_000.0},
        ]
    )
    sens = solve_sensor_placement_mclp(events, sites, {"E1": ["S1"], "E2": ["S1", "S2"], "E3": ["S2"]}, budget_dollar=30_000.0)
    assert sens.status.lower() == "optimal"
    assert sens.selected_sites == ["S2"]
    assert sens.total_weight_covered == pytest.approx(35.0)

    inflow = [0.2 + 2.5 * math.exp(-((t - 6) ** 2) / 8.0) for t in range(20)]
    det = solve_detention_basin_sizing(inflow, dt_min=5.0, max_outflow_cap_m3s=1.4, max_depth_m=2.5)
    assert det.peak_outflow_m3s <= 1.45


def test_wwtp_renewal_stochastic_and_shield():
    wwtp = solve_wwtp_energy_dispatch(
        tariff_dollar_kwh=[0.10, 0.12, 0.35, 0.38, 0.15, 0.10],
        oxygen_req_kg_h=[100.0] * 6,
        base_load_kw=[80.0] * 6,
        biogas_prod_m3_h=[60.0] * 6,
        dewater_hours_req=2.0,
    )
    assert wwtp.status.lower() == "optimal"
    assert sum(wwtp.dewatering_schedule) >= 1.99

    mains = pd.DataFrame(
        [
            {"pipe_id": "M1", "length_m": 300.0, "breaks_per_yr": 1.8, "cost_per_break_dollar": 24_000.0, "replace_cost_dollar": 180_000.0},
            {"pipe_id": "M2", "length_m": 400.0, "breaks_per_yr": 0.9, "cost_per_break_dollar": 20_000.0, "replace_cost_dollar": 220_000.0},
        ]
    )
    ren = solve_water_main_renewal(mains, annual_budget_dollar=200_000.0, horizon_years=5)
    assert ren.status.lower() == "optimal"
    assert ren.risk_reduction_pct > 0.0

    sources = pd.DataFrame(
        [
            {"source_id": "River", "reserve_cost_dollar_ml": 180.0, "var_cost_dollar_ml": 120.0, "max_capacity_ml": 120.0},
            {"source_id": "Bore", "reserve_cost_dollar_ml": 320.0, "var_cost_dollar_ml": 260.0, "max_capacity_ml": 80.0},
        ]
    )
    scens = pd.DataFrame(
        [
            {"scenario_id": "Dry", "source_id": "River", "prob": 0.3, "demand_ml": 120.0, "avail_inflow_ml": 40.0},
            {"scenario_id": "Dry", "source_id": "Bore", "prob": 0.3, "demand_ml": 120.0, "avail_inflow_ml": 80.0},
            {"scenario_id": "Wet", "source_id": "River", "prob": 0.7, "demand_ml": 90.0, "avail_inflow_ml": 120.0},
            {"scenario_id": "Wet", "source_id": "Bore", "prob": 0.7, "demand_ml": 90.0, "avail_inflow_ml": 80.0},
        ]
    )
    sup = solve_stochastic_water_supply(sources, scens)
    assert sup.status.lower() == "optimal"
    assert sup.vss_savings_dollar >= 0.0

    sh = project_safe_pump_flows([20.0, 20.0], [10.0, 10.0], [100.0, 100.0], station_min_total_m3h=80.0, station_max_total_m3h=150.0)
    assert sh.was_modified is True
    assert sh.total_flow_m3h >= 79.99
