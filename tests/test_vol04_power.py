"""Tests verifying all 12 Volume 4 power & renewable energy recipes."""

import pandas as pd
import pytest

from infraopt.power.recipes.bess_arbitrage import solve_bess_arbitrage
from infraopt.power.recipes.capacity_expansion import solve_renewable_capacity_expansion
from infraopt.power.recipes.dc_opf import solve_dc_opf
from infraopt.power.recipes.economic_dispatch import solve_economic_dispatch
from infraopt.power.recipes.ev_charging import solve_smart_ev_charging
from infraopt.power.recipes.grid_audit import audit_power_grid
from infraopt.power.recipes.grid_renewal import solve_grid_asset_renewal
from infraopt.power.recipes.microgrid_mpc import simulate_microgrid_mpc
from infraopt.power.recipes.safe_grid_shield import project_safe_grid_dispatch
from infraopt.power.recipes.stochastic_dispatch import solve_stochastic_renewable_dispatch
from infraopt.power.recipes.transmission_expansion import solve_transmission_expansion
from infraopt.power.recipes.unit_commitment import solve_unit_commitment


def _grid_frames():
    buses = pd.DataFrame(
        [
            {"bus_id": "B1", "bus_type": "slack", "base_kv": 220.0, "load_mw": 0.0},
            {"bus_id": "B2", "bus_type": "pv", "base_kv": 220.0, "load_mw": 60.0},
            {"bus_id": "B3", "bus_type": "pq", "base_kv": 220.0, "load_mw": 140.0},
        ]
    )
    lines = pd.DataFrame(
        [
            {"line_id": "LN1", "from_bus": "B1", "to_bus": "B2", "x_pu": 0.10, "limit_mw": 120.0, "status": "in_service"},
            {"line_id": "LN2", "from_bus": "B1", "to_bus": "B3", "x_pu": 0.15, "limit_mw": 90.0, "status": "in_service"},
            {"line_id": "LN3", "from_bus": "B2", "to_bus": "B3", "x_pu": 0.12, "limit_mw": 110.0, "status": "in_service"},
        ]
    )
    gens = pd.DataFrame(
        [
            {"gen_id": "HYDRO", "bus_id": "B1", "p_min_mw": 10.0, "p_max_mw": 120.0, "var_cost_nzd_mwh": 18.0, "no_load_cost_nzd_h": 120.0, "startup_cost_nzd": 800.0, "ramp_mw_h": 80.0},
            {"gen_id": "WIND", "bus_id": "B2", "p_min_mw": 0.0, "p_max_mw": 80.0, "var_cost_nzd_mwh": 5.0, "no_load_cost_nzd_h": 0.0, "startup_cost_nzd": 0.0, "ramp_mw_h": 80.0},
            {"gen_id": "GAS", "bus_id": "B3", "p_min_mw": 15.0, "p_max_mw": 140.0, "var_cost_nzd_mwh": 135.0, "no_load_cost_nzd_h": 450.0, "startup_cost_nzd": 3200.0, "ramp_mw_h": 70.0},
        ]
    )
    return buses, lines, gens


def test_grid_audit_ed_and_dc_opf():
    buses, lines, gens = _grid_frames()
    _, rep = audit_power_grid(buses, lines, gens)
    assert rep.passed is True

    ed = solve_economic_dispatch(gens, total_load_mw=200.0, reserve_req_mw=20.0)
    assert ed.status.lower() == "optimal"
    assert ed.total_dispatch_mw == pytest.approx(200.0, abs=0.1)
    assert ed.headroom_reserve_mw >= 19.9

    opf = solve_dc_opf(buses, lines, gens)
    assert opf.status.lower() == "optimal"
    assert len(opf.bus_lmps_nzd_mwh) == 3
    for lid, flow in opf.line_flows_mw.items():
        lim = float(lines.loc[lines["line_id"] == lid, "limit_mw"].iloc[0])
        assert abs(flow) <= lim + 0.1


def test_uc_bess_ev_and_microgrid():
    _, _, gens = _grid_frames()
    uc = solve_unit_commitment(gens, load_profile_mw=[90.0, 120.0, 180.0, 140.0], reserve_req_mw=15.0)
    assert uc.status.lower() == "optimal"
    for t, load in enumerate([90.0, 120.0, 180.0, 140.0]):
        assert sum(uc.dispatch_mw[g][t] for g in uc.dispatch_mw) == pytest.approx(load, abs=0.1)

    bess = solve_bess_arbitrage(
        price_nzd_mwh=[40.0, 35.0, 180.0, 220.0, 60.0, 45.0],
        site_load_mw=[8.0, 7.0, 12.0, 14.0, 9.0, 8.0],
    )
    assert bess.status.lower() == "optimal"
    assert bess.soc_mwh[-1] >= bess.soc_mwh[0] - 0.05

    vehs = pd.DataFrame(
        [
            {"vehicle_id": "EV1", "arrival_slot": 0, "departure_slot": 6, "max_power_kw": 50.0, "energy_req_kwh": 120.0},
            {"vehicle_id": "EV2", "arrival_slot": 1, "departure_slot": 6, "max_power_kw": 50.0, "energy_req_kwh": 100.0},
        ]
    )
    ev = solve_smart_ev_charging(
        vehs,
        tariff_nzd_kwh=[0.10, 0.10, 0.35, 0.35, 0.12, 0.10],
        base_load_kw=[100.0] * 6,
        transformer_limit_kw=220.0,
    )
    assert ev.status.lower() == "optimal"
    assert ev.peak_total_kw <= 220.1

    mg = simulate_microgrid_mpc(
        soc_init_kwh=100.0,
        loads_kw=[60.0, 70.0, 80.0, 90.0, 70.0, 50.0],
        pv_kw=[0.0, 30.0, 90.0, 60.0, 10.0, 0.0],
        buy_tariffs=[0.12, 0.15, 0.25, 0.35, 0.28, 0.14],
        sell_tariffs=[0.06] * 6,
        horizon=6,
    )
    assert mg.status == "optimal"
    assert min(mg.soc_kwh) >= 39.9


def test_expansion_renewal_stochastic_and_shield():
    buses, lines, gens = _grid_frames()
    cap = solve_renewable_capacity_expansion(
        demand_mw=[80.0, 100.0, 120.0, 90.0],
        solar_cf=[0.0, 0.6, 0.8, 0.1],
        wind_cf=[0.5, 0.3, 0.2, 0.6],
        hour_weight=90.0,
        max_carbon_intensity_kg_mwh=120.0,
    )
    assert cap.status.lower() == "optimal"
    assert cap.carbon_intensity_kg_mwh <= 120.5

    cand_lines = pd.DataFrame(
        [{"line_id": "CN1", "from_bus": "B1", "to_bus": "B3", "x_pu": 0.12, "limit_mw": 150.0, "annual_capex_nzd": 850_000.0}]
    )
    tep = solve_transmission_expansion(buses, lines, cand_lines, gens)
    assert tep.status.lower() == "optimal"

    assets = pd.DataFrame(
        [
            {"asset_id": "TX1", "fail_prob_per_yr": 0.06, "consequence_cost_nzd": 1_800_000.0, "replace_cost_nzd": 650_000.0},
            {"asset_id": "FD1", "fail_prob_per_yr": 0.09, "consequence_cost_nzd": 550_000.0, "replace_cost_nzd": 220_000.0},
        ]
    )
    ren = solve_grid_asset_renewal(assets, annual_budget_nzd=700_000.0, horizon_years=5)
    assert ren.status.lower() == "optimal"
    assert ren.risk_reduction_pct > 0.0

    scens = pd.DataFrame(
        [
            {"prob": 0.25, "renewable_mw": 20.0},
            {"prob": 0.50, "renewable_mw": 65.0},
            {"prob": 0.25, "renewable_mw": 110.0},
        ]
    )
    sd = solve_stochastic_renewable_dispatch(gens, scens, load_mw=200.0)
    assert sd.status.lower() == "optimal"
    assert sd.vss_savings_nzd_h >= 0.0

    sh = project_safe_grid_dispatch([6.0, 6.0], [-5.0, -5.0], [8.0, 8.0], feeder_import_limit_mw=8.0, feeder_export_limit_mw=9.0)
    assert sh.was_modified is True
    assert sh.net_power_mw <= 9.01
