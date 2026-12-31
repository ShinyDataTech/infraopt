"""Volume 3: Water & Wastewater Systems Optimization Studio."""

import json
import math
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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
from infraopt.water.recipes.detention_sizing import solve_detention_basin_sizing  # noqa: E402
from infraopt.water.recipes.main_renewal import solve_water_main_renewal  # noqa: E402
from infraopt.water.recipes.network_audit import audit_water_network  # noqa: E402
from infraopt.water.recipes.pipe_sizing_milp import solve_discrete_pipe_sizing  # noqa: E402
from infraopt.water.recipes.prv_placement import solve_prv_placement  # noqa: E402
from infraopt.water.recipes.pump_scheduling_tou import solve_fixed_pump_tou_schedule  # noqa: E402
from infraopt.water.recipes.safe_pressure_shield import project_safe_pump_flows  # noqa: E402
from infraopt.water.recipes.sensor_placement import solve_sensor_placement_mclp  # noqa: E402
from infraopt.water.recipes.stochastic_supply import solve_stochastic_water_supply  # noqa: E402
from infraopt.water.recipes.tank_mpc import simulate_tank_mpc  # noqa: E402
from infraopt.water.recipes.vsd_peak_shaving import solve_vsd_peak_shaving  # noqa: E402
from infraopt.water.recipes.wwtp_energy import solve_wwtp_energy_dispatch  # noqa: E402

st.set_page_config(page_title="Vol 3 · Water", layout="wide")
st.title("Volume 3: Water & Wastewater (`infraopt-water`)")

solver_cfg = render_solver_config_sidebar("vol03")
recipes = [
    "3.1 Water Network Audit",
    "3.2 Discrete DN Pipe Sizing",
    "3.3 PRV Placement",
    "3.4 ToU Pump Scheduling",
    "3.5 VSD Peak Shaving",
    "3.6 Tank Level MPC",
    "3.7 Sensor Placement (MCLP)",
    "3.8 Detention Basin Sizing (NLP)",
    "3.9 WWTP Energy & Biogas CHP",
    "3.10 Water Main Renewal",
    "3.11 Stochastic Water Supply",
    "3.12 Safe Pressure Shield (QP)",
]
choice = st.sidebar.selectbox("Select Recipe", recipes, key="vol03_recipe")

if choice == "3.1 Water Network Audit":
    junc_df, jb = load_or_upload_csv("v3_1_j", "vol03/junctions.csv", "Junctions CSV")
    pipes_df, pb = load_or_upload_csv("v3_1_p", "vol03/pipes.csv", "Pipes CSV")
    if st.button("Run Optimization", type="primary", key="run_v3_1"):
        _, rep = audit_water_network(junc_df, pipes_df)
        st.session_state["res::v3_1"] = (rep, jb + pb)
    if "res::v3_1" in st.session_state:
        rep, inp = st.session_state["res::v3_1"]
        render_solver_status_banner("ok" if rep.passed else "failed", label="Audit Status")
        render_scenario_comparison("v3_1", {"Demand (L/s)": rep.total_demand_ls, "Open Pipes": float(rep.open_pipe_count), "Sources": float(rep.source_count)})
        detail_df = pd.DataFrame([{"issue": i} for i in rep.issues]) if rep.issues else pd.DataFrame([{"issue": "None"}])
        render_export_bar("3.1", "Volume 3", inp, "networkx", "ok" if rep.passed else "issues", rep.passed, {"total_demand_ls": rep.total_demand_ls}, detail_df)

elif choice == "3.2 Discrete DN Pipe Sizing":
    pipes_df, pb = load_or_upload_csv("v3_2_p", "vol03/pipes.csv", "Pipes CSV")
    cat_df, cb = load_or_upload_csv("v3_2_c", "vol03/dn_catalog.csv", "DN Catalog CSV")
    max_hl = st.sidebar.slider("Max Total Head Loss (m)", 10.0, 80.0, 40.0, 5.0)
    if st.button("Run Optimization", type="primary", key="run_v3_2"):
        res = solve_discrete_pipe_sizing(pipes_df, cat_df, max_total_head_loss_m=max_hl, solver_cfg=solver_cfg)
        st.session_state["res::v3_2"] = (res, pb + cb)
    if "res::v3_2" in st.session_state:
        res, inp = st.session_state["res::v3_2"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_2", {"Total Annual Cost": res.total_annual_cost_nzd, "Total Head Loss (m)": res.total_head_loss_m})
        detail_df = pd.DataFrame([s.model_dump() for s in res.selections])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("3.2", "Volume 3", inp, solver_cfg.backend, res.status, res.status == "optimal", {"total_annual_cost_nzd": res.total_annual_cost_nzd}, detail_df)

elif choice == "3.3 PRV Placement":
    z_df, zb = load_or_upload_csv("v3_3_z", "vol03/prv_zones.csv", "Zones CSV")
    p_df, pb = load_or_upload_csv("v3_3_p", "vol03/prv_candidates.csv", "PRV Candidates CSV")
    if st.button("Run Optimization", type="primary", key="run_v3_3"):
        res = solve_prv_placement(z_df, p_df, {"Z1": ["PRV1"], "Z2": ["PRV1", "PRV2"], "Z3": ["PRV2"]}, solver_cfg=solver_cfg)
        st.session_state["res::v3_3"] = (res, zb + pb)
    if "res::v3_3" in st.session_state:
        res, inp = st.session_state["res::v3_3"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_3", {"Avg Pressure Before (m)": res.avg_pressure_before_m, "Avg Pressure After (m)": res.avg_pressure_after_m})
        detail_df = pd.DataFrame([{"prv_id": k, "drop_m": v} for k, v in res.prv_setpoints_drop_m.items()])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("3.3", "Volume 3", inp, solver_cfg.backend, res.status, res.status == "optimal", {"avg_pressure_after_m": res.avg_pressure_after_m}, detail_df)

elif choice == "3.4 ToU Pump Scheduling":
    p_df, pb = load_or_upload_csv("v3_4_p", "vol03/pumps.csv", "Pumps CSV")
    tariffs = [0.09, 0.08, 0.09, 0.12, 0.25, 0.36, 0.40, 0.32, 0.20, 0.14, 0.10, 0.09]
    demands = [60.0] * 12
    if st.button("Run Optimization", type="primary", key="run_v3_4"):
        res = solve_fixed_pump_tou_schedule(p_df, tariffs, demands, v_init_m3=400.0, v_min_m3=200.0, v_max_m3=1100.0, solver_cfg=solver_cfg)
        st.session_state["res::v3_4"] = (res, pb)
    if "res::v3_4" in st.session_state:
        res, inp = st.session_state["res::v3_4"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_4", {"Energy Cost (NZD)": res.total_energy_cost_nzd, "Startups": float(res.total_startups), "Energy (kWh)": res.total_kwh})
        st.plotly_chart(px.line(y=res.tank_volume_m3, title="Tank Storage Trajectory (m3)", labels={"x": "Hour", "y": "Volume (m3)"}), use_container_width=True)
        detail_df = pd.DataFrame({"hour": list(range(len(tariffs))), "tariff": tariffs, **res.pump_on_matrix})
        render_export_bar("3.4", "Volume 3", inp, solver_cfg.backend, res.status, res.status == "optimal", {"energy_cost_nzd": res.total_energy_cost_nzd}, detail_df)

elif choice == "3.5 VSD Peak Shaving":
    dem_chg = st.sidebar.slider("Demand Charge (NZD/kW-day)", 0.0, 2.0, 0.65, 0.05)
    curve_df = pd.DataFrame([{"flow_m3h": 0.0, "power_kw": 0.0}, {"flow_m3h": 60.0, "power_kw": 16.0}, {"flow_m3h": 120.0, "power_kw": 42.0}])
    tariffs = [0.09, 0.08, 0.09, 0.14, 0.30, 0.38, 0.35, 0.20, 0.12, 0.09]
    demands = [50.0] * 10
    if st.button("Run Optimization", type="primary", key="run_v3_5"):
        res = solve_vsd_peak_shaving(curve_df, tariffs, demands, v_init_m3=350.0, v_min_m3=150.0, v_max_m3=900.0, demand_charge_nzd_kw_day=dem_chg, solver_cfg=solver_cfg)
        st.session_state["res::v3_5"] = (res, curve_df.to_csv(index=False).encode("utf-8"))
    if "res::v3_5" in st.session_state:
        res, inp = st.session_state["res::v3_5"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_5", {"Total Cost (NZD)": res.total_cost_nzd, "Peak Power (kW)": res.peak_power_kw})
        detail_df = pd.DataFrame({"hour": list(range(len(res.hourly_power_kw))), "power_kw": res.hourly_power_kw, "flow_m3h": res.hourly_flow_m3h})
        st.plotly_chart(px.bar(detail_df, x="hour", y="power_kw", title="VSD Hourly Power (kW)"), use_container_width=True)
        render_export_bar("3.5", "Volume 3", inp, solver_cfg.backend, res.status, res.status == "optimal", {"total_cost_nzd": res.total_cost_nzd, "peak_power_kw": res.peak_power_kw}, detail_df)

elif choice == "3.6 Tank Level MPC":
    horizon = st.sidebar.slider("MPC Horizon (h)", 4, 24, 12, 2)
    tariffs = [0.09, 0.08, 0.10, 0.16, 0.34, 0.42, 0.36, 0.22, 0.14, 0.10, 0.09, 0.08]
    demands = [65.0, 60.0, 75.0, 95.0, 110.0, 105.0, 90.0, 80.0, 75.0, 65.0, 60.0, 58.0]
    if st.button("Run Optimization", type="primary", key="run_v3_6"):
        res = simulate_tank_mpc(600.0, tariffs, demands, horizon=horizon)
        st.session_state["res::v3_6"] = (res, json.dumps({"tariffs": tariffs, "demands": demands}).encode("utf-8"))
    if "res::v3_6" in st.session_state:
        res, inp = st.session_state["res::v3_6"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_6", {"Energy Cost (NZD)": res.total_energy_cost_nzd, "Min Tank (m3)": res.min_tank_volume_m3, "Max Tank (m3)": res.max_tank_volume_m3})
        detail_df = pd.DataFrame({"hour": list(range(len(res.pump_flow_m3h))), "pump_flow_m3h": res.pump_flow_m3h, "tank_volume_m3": res.tank_volume_m3[:-1]})
        st.plotly_chart(px.line(detail_df, x="hour", y="tank_volume_m3", title="Closed-Loop Tank Volume (m3)"), use_container_width=True)
        render_export_bar("3.6", "Volume 3", inp, "scipy-highs", res.status, True, {"energy_cost_nzd": res.total_energy_cost_nzd}, detail_df)

elif choice == "3.7 Sensor Placement (MCLP)":
    budget = st.sidebar.slider("Sensor Budget (NZD)", 20_000.0, 100_000.0, 50_000.0, 5_000.0)
    events = pd.DataFrame([{"event_id": "E1", "risk_weight": 15.0}, {"event_id": "E2", "risk_weight": 25.0}, {"event_id": "E3", "risk_weight": 18.0}, {"event_id": "E4", "risk_weight": 12.0}])
    sites = pd.DataFrame([{"site_id": "S1", "install_cost_nzd": 20_000.0}, {"site_id": "S2", "install_cost_nzd": 28_000.0}, {"site_id": "S3", "install_cost_nzd": 22_000.0}])
    cov = {"E1": ["S1"], "E2": ["S1", "S2"], "E3": ["S2", "S3"], "E4": ["S3"]}
    if st.button("Run Optimization", type="primary", key="run_v3_7"):
        res = solve_sensor_placement_mclp(events, sites, cov, budget_nzd=budget, solver_cfg=solver_cfg)
        st.session_state["res::v3_7"] = (res, events.to_csv(index=False).encode("utf-8"))
    if "res::v3_7" in st.session_state:
        res, inp = st.session_state["res::v3_7"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_7", {"Coverage (%)": res.coverage_pct, "Total Cost (NZD)": res.total_cost_nzd})
        detail_df = pd.DataFrame([{"selected_site": s} for s in res.selected_sites])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("3.7", "Volume 3", inp, solver_cfg.backend, res.status, res.status == "optimal", {"coverage_pct": res.coverage_pct}, detail_df)

elif choice == "3.8 Detention Basin Sizing (NLP)":
    cap = st.sidebar.slider("Max Outflow Cap (m3/s)", 0.8, 2.5, 1.4, 0.1)
    inflow = [0.2 + 2.6 * math.exp(-((t - 7) ** 2) / 9.0) for t in range(24)]
    if st.button("Run Optimization", type="primary", key="run_v3_8"):
        res = solve_detention_basin_sizing(inflow, dt_min=5.0, max_outflow_cap_m3s=cap, max_depth_m=2.5)
        st.session_state["res::v3_8"] = (res, json.dumps({"cap": cap, "inflow": inflow}).encode("utf-8"))
    if "res::v3_8" in st.session_state:
        res, inp = st.session_state["res::v3_8"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_8", {"Basin Area (m2)": res.basin_area_m2, "Max Storage (m3)": res.max_storage_m3, "Estimated Cost (NZD)": res.estimated_cost_nzd})
        fig = go.Figure()
        fig.add_trace(go.Scatter(name="Inflow (m3/s)", y=inflow))
        fig.add_trace(go.Scatter(name="Outflow (m3/s)", y=res.outflow_hydrograph_m3s))
        fig.add_hline(y=cap, line_dash="dash", line_color="red", annotation_text="Outflow Cap")
        fig.update_layout(title="Stormwater Hydrograph Attenuation")
        st.plotly_chart(fig, use_container_width=True)
        detail_df = pd.DataFrame({"step": list(range(len(inflow))), "inflow_m3s": inflow, "outflow_m3s": res.outflow_hydrograph_m3s, "storage_m3": res.storage_m3})
        render_export_bar("3.8", "Volume 3", inp, "scipy-SLSQP", res.status, res.peak_outflow_m3s <= cap + 0.05, {"basin_area_m2": res.basin_area_m2}, detail_df)

elif choice == "3.9 WWTP Energy & Biogas CHP":
    dew_h = st.sidebar.slider("Daily Dewatering Hours", 1.0, 6.0, 3.0, 0.5)
    tariffs = [0.09, 0.10, 0.14, 0.28, 0.38, 0.36, 0.22, 0.15, 0.11, 0.09]
    if st.button("Run Optimization", type="primary", key="run_v3_9"):
        res = solve_wwtp_energy_dispatch(tariffs, [100.0] * 10, [80.0] * 10, [65.0] * 10, dewater_hours_req=dew_h, solver_cfg=solver_cfg)
        st.session_state["res::v3_9"] = (res, json.dumps({"tariffs": tariffs, "dew_h": dew_h}).encode("utf-8"))
    if "res::v3_9" in st.session_state:
        res, inp = st.session_state["res::v3_9"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_9", {"Grid Cost (NZD)": res.grid_cost_nzd, "Grid kWh": res.total_grid_kwh, "CHP Offset kWh": res.total_chp_kwh})
        detail_df = pd.DataFrame({"hour": list(range(len(tariffs))), "grid_kw": res.grid_import_kw, "chp_kw": res.chp_dispatch_kw})
        st.plotly_chart(px.area(detail_df.melt(id_vars="hour"), x="hour", y="value", color="variable", title="WWTP Grid vs. Biogas CHP Dispatch (kW)"), use_container_width=True)
        render_export_bar("3.9", "Volume 3", inp, solver_cfg.backend, res.status, res.status == "optimal", {"grid_cost_nzd": res.grid_cost_nzd}, detail_df)

elif choice == "3.10 Water Main Renewal":
    mains_df, mb = load_or_upload_csv("v3_10_m", "vol03/renewal_mains.csv", "Water Mains CSV")
    budget = st.sidebar.slider("Annual Renewal Budget (NZD)", 150_000.0, 600_000.0, 300_000.0, 25_000.0)
    if st.button("Run Optimization", type="primary", key="run_v3_10"):
        res = solve_water_main_renewal(mains_df, annual_budget_nzd=budget, horizon_years=6, solver_cfg=solver_cfg)
        st.session_state["res::v3_10"] = (res, mb)
    if "res::v3_10" in st.session_state:
        res, inp = st.session_state["res::v3_10"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_10", {"Total Spend (NZD)": res.total_spend_nzd, "Risk Reduction (%)": res.risk_reduction_pct})
        detail_df = pd.DataFrame([s.model_dump() for s in res.schedule]) if res.schedule else pd.DataFrame([{"note": "none"}])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("3.10", "Volume 3", inp, solver_cfg.backend, res.status, res.status == "optimal", {"risk_reduction_pct": res.risk_reduction_pct}, detail_df)

elif choice == "3.11 Stochastic Water Supply":
    src_df, sb = load_or_upload_csv("v3_11_src", "vol03/water_sources.csv", "Sources CSV")
    sc_df, scb = load_or_upload_csv("v3_11_sc", "vol03/supply_scenarios.csv", "Scenarios CSV")
    if st.button("Run Optimization", type="primary", key="run_v3_11"):
        res = solve_stochastic_water_supply(src_df, sc_df, solver_cfg=solver_cfg)
        st.session_state["res::v3_11"] = (res, sb + scb)
    if "res::v3_11" in st.session_state:
        res, inp = st.session_state["res::v3_11"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_11", {"Expected Cost (NZD)": res.expected_total_cost_nzd, "VSS Savings (NZD)": res.vss_savings_nzd, "Shortfall (ML)": res.expected_shortfall_ml})
        detail_df = pd.DataFrame([{"source_id": k, "committed_ml": v} for k, v in res.committed_capacity_ml.items()])
        st.plotly_chart(px.bar(detail_df, x="source_id", y="committed_ml", title="Committed Bulk Water Source Capacity (ML)"), use_container_width=True)
        render_export_bar("3.11", "Volume 3", inp, solver_cfg.backend, res.status, res.status == "optimal", {"vss_savings_nzd": res.vss_savings_nzd}, detail_df)

elif choice == "3.12 Safe Pressure Shield (QP)":
    q1 = st.sidebar.slider("Raw Pump 1 (m3/h)", 0.0, 120.0, 25.0, 5.0)
    q2 = st.sidebar.slider("Raw Pump 2 (m3/h)", 0.0, 120.0, 25.0, 5.0)
    if st.button("Run Optimization", type="primary", key="run_v3_12"):
        res = project_safe_pump_flows([q1, q2], [10.0, 10.0], [110.0, 110.0], 80.0, 180.0)
        st.session_state["res::v3_12"] = (res, json.dumps({"q": [q1, q2]}).encode("utf-8"))
    if "res::v3_12" in st.session_state:
        res, inp = st.session_state["res::v3_12"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_12", {"Total Safe Flow (m3/h)": res.total_flow_m3h, "Intervention Norm": res.intervention_norm_m3h})
        detail_df = pd.DataFrame({"pump": ["P1", "P2"], "raw_m3h": res.raw_flows_m3h, "safe_m3h": res.safe_flows_m3h})
        st.plotly_chart(px.bar(detail_df.melt(id_vars="pump"), x="pump", y="value", color="variable", barmode="group", title="Raw RL vs. Pressure-Safe Pump Flows"), use_container_width=True)
        render_export_bar("3.12", "Volume 3", inp, "scipy-SLSQP", res.status, True, {"was_modified": res.was_modified}, detail_df, safety_shield_intervened=res.was_modified)
