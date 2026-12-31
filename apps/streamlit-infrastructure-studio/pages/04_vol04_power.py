"""Volume 4: Power & Renewable Energy Optimization Studio."""

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from components.export_panel import render_export_bar  # noqa: E402
from components.sample_data import load_or_upload_csv  # noqa: E402
from components.scenario_compare import render_scenario_comparison  # noqa: E402
from components.ui_helpers import (  # noqa: E402
    render_solver_config_sidebar,
    render_solver_status_banner,
)
from infraopt.power.recipes.bess_arbitrage import solve_bess_arbitrage  # noqa: E402
from infraopt.power.recipes.capacity_expansion import (  # noqa: E402
    solve_renewable_capacity_expansion,
)
from infraopt.power.recipes.dc_opf import solve_dc_opf  # noqa: E402
from infraopt.power.recipes.economic_dispatch import solve_economic_dispatch  # noqa: E402
from infraopt.power.recipes.ev_charging import solve_smart_ev_charging  # noqa: E402
from infraopt.power.recipes.grid_audit import audit_power_grid  # noqa: E402
from infraopt.power.recipes.grid_renewal import solve_grid_asset_renewal  # noqa: E402
from infraopt.power.recipes.microgrid_mpc import simulate_microgrid_mpc  # noqa: E402
from infraopt.power.recipes.safe_grid_shield import project_safe_grid_dispatch  # noqa: E402
from infraopt.power.recipes.stochastic_dispatch import (  # noqa: E402
    solve_stochastic_renewable_dispatch,
)
from infraopt.power.recipes.transmission_expansion import solve_transmission_expansion  # noqa: E402
from infraopt.power.recipes.unit_commitment import solve_unit_commitment  # noqa: E402

st.set_page_config(page_title="Vol 4 · Power", layout="wide")
st.title("Volume 4: Power & Renewable Energy (`infraopt-power`)")

solver_cfg = render_solver_config_sidebar("vol04")
recipes = [
    "4.1 Grid Topology Audit",
    "4.2 Economic Dispatch (ED)",
    "4.3 DC-OPF & Nodal LMPs",
    "4.4 Unit Commitment (MILP)",
    "4.5 BESS Arbitrage & Peak Shaving",
    "4.6 Smart EV Depot Charging",
    "4.7 Microgrid MPC",
    "4.8 Renewable Capacity Expansion",
    "4.9 Transmission Expansion (TEP)",
    "4.10 Grid Asset Renewal",
    "4.11 Stochastic Renewable Dispatch",
    "4.12 Safe Grid Dispatch Shield",
]
choice = st.sidebar.selectbox("Select Recipe", recipes, key="vol04_recipe")

buses_df, bb = load_or_upload_csv("v4_buses", "vol04/buses.csv", "Buses CSV (optional)")
lines_df, lb = load_or_upload_csv("v4_lines", "vol04/lines.csv", "Lines CSV (optional)")
gens_df, gb = load_or_upload_csv("v4_gens", "vol04/generators.csv", "Generators CSV (optional)")

if choice == "4.1 Grid Topology Audit":
    if st.button("Run Optimization", type="primary", key="run_v4_1"):
        _, rep = audit_power_grid(buses_df, lines_df, gens_df)
        st.session_state["res::v4_1"] = (rep, bb + lb + gb)
    if "res::v4_1" in st.session_state:
        rep, inp = st.session_state["res::v4_1"]
        render_solver_status_banner("ok" if rep.passed else "failed", label="Audit Status")
        render_scenario_comparison("v4_1", {"Load (MW)": rep.total_load_mw, "Gen Max (MW)": rep.total_gen_max_mw, "Reserve Margin (%)": rep.reserve_margin_pct})
        detail_df = pd.DataFrame([{"issue": i} for i in rep.issues]) if rep.issues else pd.DataFrame([{"issue": "None"}])
        render_export_bar("4.1", "Volume 4", inp, "networkx", "ok" if rep.passed else "issues", rep.passed, {"reserve_margin_pct": rep.reserve_margin_pct}, detail_df)

elif choice == "4.2 Economic Dispatch (ED)":
    load_mw = st.sidebar.slider("Total Load (MW)", 50.0, 320.0, 200.0, 10.0)
    res_mw = st.sidebar.slider("Spinning Reserve (MW)", 0.0, 60.0, 20.0, 5.0)
    if st.button("Run Optimization", type="primary", key="run_v4_2"):
        res = solve_economic_dispatch(gens_df, load_mw, reserve_req_mw=res_mw, solver_cfg=solver_cfg)
        st.session_state["res::v4_2"] = (res, gb)
    if "res::v4_2" in st.session_state:
        res, inp = st.session_state["res::v4_2"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v4_2", {"Total Cost (NZD/h)": res.total_cost_nzd_h, "SMP (NZD/MWh)": float(res.system_marginal_price_nzd_mwh or 0.0)})
        detail_df = pd.DataFrame([{"gen_id": k, "dispatch_mw": v} for k, v in res.dispatch_mw.items()])
        st.plotly_chart(px.bar(detail_df, x="gen_id", y="dispatch_mw", title="Merit-Order Generator Dispatch (MW)"), use_container_width=True)
        render_export_bar("4.2", "Volume 4", inp, solver_cfg.backend, res.status, res.status == "optimal", {"total_cost_nzd_h": res.total_cost_nzd_h}, detail_df)

elif choice == "4.3 DC-OPF & Nodal LMPs":
    if st.button("Run Optimization", type="primary", key="run_v4_3"):
        res = solve_dc_opf(buses_df, lines_df, gens_df, solver_cfg=solver_cfg)
        st.session_state["res::v4_3"] = (res, bb + lb + gb)
    if "res::v4_3" in st.session_state:
        res, inp = st.session_state["res::v4_3"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v4_3", {"Total Cost (NZD/h)": res.total_cost_nzd_h, "Congested Lines": float(len(res.congested_lines))})
        detail_df = pd.DataFrame([{"bus_id": k, "lmp_nzd_mwh": v} for k, v in res.bus_lmps_nzd_mwh.items()])
        st.plotly_chart(px.bar(detail_df, x="bus_id", y="lmp_nzd_mwh", title="Nodal Locational Marginal Prices (NZD/MWh)"), use_container_width=True)
        render_export_bar("4.3", "Volume 4", inp, solver_cfg.backend, res.status, res.status == "optimal", {"total_cost_nzd_h": res.total_cost_nzd_h}, detail_df)

elif choice == "4.4 Unit Commitment (MILP)":
    profile = [110.0, 125.0, 165.0, 210.0, 195.0, 150.0, 130.0, 115.0]
    if st.button("Run Optimization", type="primary", key="run_v4_4"):
        res = solve_unit_commitment(gens_df, profile, reserve_req_mw=15.0, solver_cfg=solver_cfg)
        st.session_state["res::v4_4"] = (res, gb)
    if "res::v4_4" in st.session_state:
        res, inp = st.session_state["res::v4_4"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v4_4", {"Total Cost (NZD)": res.total_cost_nzd, "Startup Cost (NZD)": res.total_startup_cost_nzd, "Startups": float(res.total_startups)})
        detail_df = pd.DataFrame({"hour": list(range(len(profile))), **res.dispatch_mw})
        st.plotly_chart(px.area(detail_df.melt(id_vars="hour"), x="hour", y="value", color="variable", title="Unit Commitment Dispatch Stack (MW)"), use_container_width=True)
        render_export_bar("4.4", "Volume 4", inp, solver_cfg.backend, res.status, res.status == "optimal", {"total_cost_nzd": res.total_cost_nzd}, detail_df)

elif choice == "4.5 BESS Arbitrage & Peak Shaving":
    deg = st.sidebar.slider("Degradation Cost (NZD/MWh)", 1.0, 25.0, 8.0, 1.0)
    prices = [35.0, 30.0, 45.0, 180.0, 240.0, 200.0, 90.0, 50.0]
    loads = [8.0, 7.0, 10.0, 14.0, 16.0, 15.0, 11.0, 9.0]
    if st.button("Run Optimization", type="primary", key="run_v4_5"):
        res = solve_bess_arbitrage(prices, loads, deg_cost_nzd_mwh=deg, solver_cfg=solver_cfg)
        st.session_state["res::v4_5"] = (res, json.dumps({"prices": prices, "deg": deg}).encode("utf-8"))
    if "res::v4_5" in st.session_state:
        res, inp = st.session_state["res::v4_5"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v4_5", {"Total Cost (NZD)": res.total_cost_nzd, "Peak Import (MW)": res.peak_import_mw})
        detail_df = pd.DataFrame({"hour": list(range(len(prices))), "charge_mw": res.charge_mw, "discharge_mw": res.discharge_mw, "soc_mwh": res.soc_mwh[:-1]})
        st.plotly_chart(px.line(detail_df, x="hour", y="soc_mwh", title="BESS State of Charge (MWh)"), use_container_width=True)
        render_export_bar("4.5", "Volume 4", inp, solver_cfg.backend, res.status, res.status == "optimal", {"total_cost_nzd": res.total_cost_nzd}, detail_df)

elif choice == "4.6 Smart EV Depot Charging":
    ev_df, eb = load_or_upload_csv("v4_6_ev", "vol04/ev_fleet.csv", "EV Fleet CSV")
    tx_lim = st.sidebar.slider("Transformer Limit (kW)", 150.0, 400.0, 240.0, 10.0)
    tariffs = [0.09, 0.08, 0.08, 0.10, 0.12, 0.22, 0.34, 0.36, 0.28, 0.18]
    if st.button("Run Optimization", type="primary", key="run_v4_6"):
        res = solve_smart_ev_charging(ev_df, tariffs, [90.0] * 10, transformer_limit_kw=tx_lim, solver_cfg=solver_cfg)
        st.session_state["res::v4_6"] = (res, eb)
    if "res::v4_6" in st.session_state:
        res, inp = st.session_state["res::v4_6"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v4_6", {"Total Cost (NZD)": res.total_cost_nzd, "Peak Depot Load (kW)": res.peak_total_kw})
        detail_df = pd.DataFrame({"hour": list(range(len(res.total_ev_load_kw))), "ev_load_kw": res.total_ev_load_kw})
        st.plotly_chart(px.bar(detail_df, x="hour", y="ev_load_kw", title="Optimized EV Depot Load (kW)"), use_container_width=True)
        render_export_bar("4.6", "Volume 4", inp, solver_cfg.backend, res.status, res.status == "optimal", {"peak_total_kw": res.peak_total_kw}, detail_df)

elif choice == "4.7 Microgrid MPC":
    horizon = st.sidebar.slider("MPC Horizon (h)", 4, 12, 8, 1)
    loads = [60.0, 70.0, 85.0, 95.0, 90.0, 75.0, 65.0, 55.0]
    pv = [0.0, 25.0, 85.0, 110.0, 75.0, 20.0, 0.0, 0.0]
    if st.button("Run Optimization", type="primary", key="run_v4_7"):
        res = simulate_microgrid_mpc(100.0, loads, pv, [0.12, 0.14, 0.22, 0.34, 0.38, 0.30, 0.16, 0.12], [0.06] * 8, horizon=horizon)
        st.session_state["res::v4_7"] = (res, json.dumps({"loads": loads, "pv": pv}).encode("utf-8"))
    if "res::v4_7" in st.session_state:
        res, inp = st.session_state["res::v4_7"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v4_7", {"Net Cost (NZD)": res.total_net_cost_nzd, "Self-Consumption (%)": res.self_consumption_pct})
        detail_df = pd.DataFrame({"hour": list(range(len(loads))), "import_kw": res.grid_import_kw, "export_kw": res.grid_export_kw, "soc_kwh": res.soc_kwh[:-1]})
        st.plotly_chart(px.line(detail_df, x="hour", y="soc_kwh", title="Microgrid Battery SoC (kWh)"), use_container_width=True)
        render_export_bar("4.7", "Volume 4", inp, "scipy-highs", res.status, True, {"net_cost_nzd": res.total_net_cost_nzd}, detail_df)

elif choice == "4.8 Renewable Capacity Expansion":
    max_co2 = st.sidebar.slider("Max CO2 Intensity (kg/MWh)", 0.0, 250.0, 80.0, 10.0)
    if st.button("Run Optimization", type="primary", key="run_v4_8"):
        res = solve_renewable_capacity_expansion([80.0, 100.0, 125.0, 110.0, 90.0, 75.0], [0.0, 0.4, 0.8, 0.7, 0.15, 0.0], [0.55, 0.4, 0.25, 0.3, 0.5, 0.6], hour_weight=60.0, max_carbon_intensity_kg_mwh=max_co2, solver_cfg=solver_cfg)
        st.session_state["res::v4_8"] = (res, f"co2:{max_co2}".encode())
    if "res::v4_8" in st.session_state:
        res, inp = st.session_state["res::v4_8"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v4_8", {"Solar (MW)": res.solar_mw, "Wind (MW)": res.wind_mw, "BESS (MWh)": res.bess_mwh, "Renewable (%)": res.renewable_share_pct})
        detail_df = pd.DataFrame([{"tech": "Solar MW", "val": res.solar_mw}, {"tech": "Wind MW", "val": res.wind_mw}, {"tech": "Firm MW", "val": res.firm_mw}, {"tech": "BESS MWh", "val": res.bess_mwh}])
        st.plotly_chart(px.bar(detail_df, x="tech", y="val", title="Optimal Capacity Mix"), use_container_width=True)
        render_export_bar("4.8", "Volume 4", inp, solver_cfg.backend, res.status, res.status == "optimal", {"annual_cost_nzd": res.total_annual_cost_nzd}, detail_df)

elif choice == "4.9 Transmission Expansion (TEP)":
    cand_df, cb = load_or_upload_csv("v4_9_c", "vol04/candidate_lines.csv", "Candidate Lines CSV")
    if st.button("Run Optimization", type="primary", key="run_v4_9"):
        res = solve_transmission_expansion(buses_df, lines_df, cand_df, gens_df, solver_cfg=solver_cfg)
        st.session_state["res::v4_9"] = (res, bb + lb + cb + gb)
    if "res::v4_9" in st.session_state:
        res, inp = st.session_state["res::v4_9"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v4_9", {"Annual CapEx": res.annual_capex_nzd, "Annual OpEx": res.annual_opex_nzd})
        detail_df = pd.DataFrame([{"line_id": k, "flow_mw": v} for k, v in res.candidate_flows_mw.items()]) if res.candidate_flows_mw else pd.DataFrame([{"note": "No new lines needed"}])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("4.9", "Volume 4", inp, solver_cfg.backend, res.status, res.status == "optimal", {"built": ",".join(res.built_lines)}, detail_df)

elif choice == "4.10 Grid Asset Renewal":
    ga_df, ab = load_or_upload_csv("v4_10_a", "vol04/grid_assets.csv", "Grid Assets CSV")
    budget = st.sidebar.slider("Annual Budget (NZD)", 300_000.0, 1_500_000.0, 800_000.0, 50_000.0)
    if st.button("Run Optimization", type="primary", key="run_v4_10"):
        res = solve_grid_asset_renewal(ga_df, annual_budget_nzd=budget, horizon_years=6, solver_cfg=solver_cfg)
        st.session_state["res::v4_10"] = (res, ab)
    if "res::v4_10" in st.session_state:
        res, inp = st.session_state["res::v4_10"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v4_10", {"Total Spend (NZD)": res.total_spend_nzd, "Risk Reduction (%)": res.risk_reduction_pct})
        detail_df = pd.DataFrame([s.model_dump() for s in res.schedule]) if res.schedule else pd.DataFrame([{"note": "none"}])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("4.10", "Volume 4", inp, solver_cfg.backend, res.status, res.status == "optimal", {"risk_reduction_pct": res.risk_reduction_pct}, detail_df)

elif choice == "4.11 Stochastic Renewable Dispatch":
    sc_df, sb = load_or_upload_csv("v4_11_s", "vol04/renewable_scenarios.csv", "Renewable Scenarios CSV")
    if st.button("Run Optimization", type="primary", key="run_v4_11"):
        res = solve_stochastic_renewable_dispatch(gens_df, sc_df, load_mw=200.0, solver_cfg=solver_cfg)
        st.session_state["res::v4_11"] = (res, gb + sb)
    if "res::v4_11" in st.session_state:
        res, inp = st.session_state["res::v4_11"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v4_11", {"Expected Cost (NZD/h)": res.expected_total_cost_nzd_h, "VSS Savings (NZD/h)": res.vss_savings_nzd_h})
        detail_df = pd.DataFrame([{"gen_id": k, "base_mw": v} for k, v in res.base_dispatch_mw.items()])
        st.plotly_chart(px.bar(detail_df, x="gen_id", y="base_mw", title="Committed First-Stage Dispatch (MW)"), use_container_width=True)
        render_export_bar("4.11", "Volume 4", inp, solver_cfg.backend, res.status, res.status == "optimal", {"vss_savings_nzd_h": res.vss_savings_nzd_h}, detail_df)

elif choice == "4.12 Safe Grid Dispatch Shield":
    p1 = st.sidebar.slider("Raw Inverter 1 (MW)", -6.0, 8.0, 6.0, 0.5)
    p2 = st.sidebar.slider("Raw Inverter 2 (MW)", -6.0, 8.0, 6.0, 0.5)
    if st.button("Run Optimization", type="primary", key="run_v4_12"):
        res = project_safe_grid_dispatch([p1, p2], [-5.0, -5.0], [8.0, 8.0], 8.0, 9.0)
        st.session_state["res::v4_12"] = (res, json.dumps({"p": [p1, p2]}).encode("utf-8"))
    if "res::v4_12" in st.session_state:
        res, inp = st.session_state["res::v4_12"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v4_12", {"Net Power (MW)": res.net_power_mw, "Intervention Norm (MW)": res.intervention_norm_mw})
        detail_df = pd.DataFrame({"inverter": ["INV1", "INV2"], "raw_mw": res.raw_dispatch_mw, "safe_mw": res.safe_dispatch_mw})
        st.plotly_chart(px.bar(detail_df.melt(id_vars="inverter"), x="inverter", y="value", color="variable", barmode="group", title="Raw RL vs. Grid-Safe Inverter Dispatch"), use_container_width=True)
        render_export_bar("4.12", "Volume 4", inp, "scipy-SLSQP", res.status, True, {"was_modified": res.was_modified}, detail_df, safety_shield_intervened=res.was_modified)
