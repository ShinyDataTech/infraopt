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
from infraopt.water import (  # noqa: E402
    audit_water_network,
    compare_flat_vs_tou_pumping,
    compare_tank_mpc_vs_rule_based,
    compare_wwtp_with_and_without_chp,
    compute_hydraulic_profile,
    project_safe_pump_flows,
    simulate_pressure_shield_episode,
    simulate_tank_mpc,
    solve_continuous_pipe_sizing,
    solve_cvar_water_supply,
    solve_detention_basin_sizing,
    solve_discrete_pipe_sizing,
    solve_fixed_pump_tou_schedule,
    solve_multi_storm_detention,
    solve_prv_placement,
    solve_sensor_placement_mclp,
    solve_stochastic_water_supply,
    solve_vsd_peak_shaving,
    solve_water_main_renewal,
    solve_wwtp_energy_dispatch,
    sweep_outflow_cap_pareto,
    sweep_pipe_headloss_pareto,
    sweep_prv_leakage_curve,
    sweep_renewal_budget_frontier,
    sweep_sensor_budget_curve,
    sweep_supply_risk_frontier,
    sweep_vsd_demand_charge,
)

st.set_page_config(page_title="Vol 3 · Water", layout="wide")
st.title("Volume 3: Water & Wastewater (`infraopt-water`)")
st.caption("Veridia Regional Infrastructure Authority (VRIA) · All financial values in Dollar ($)")

_PRV_UPSTREAM_MAP = {
    "Z1": ["PRV1", "PRV2"],
    "Z2": ["PRV1", "PRV2"],
    "Z3": ["PRV1", "PRV3"],
    "Z4": ["PRV1", "PRV3", "PRV5"],
    "Z5": ["PRV1", "PRV3", "PRV4"],
    "Z6": ["PRV1", "PRV3", "PRV4", "PRV5"],
}


def _load_cov_map(df: pd.DataFrame) -> dict[str, list[str]]:
    return {str(r.event_id): str(r.covered_sites).split("|") for r in df.itertuples(index=False)}


solver_cfg = render_solver_config_sidebar("vol03")
recipes = [
    "3.1 Water Network Audit (Ch 1)",
    "3.1b Hydraulic Grade Line Profile (Ch 1)",
    "3.2 Discrete DN Pipe Sizing MILP (Ch 2)",
    "3.2b Continuous NLP & Head-Loss Pareto (Ch 2)",
    "3.3 PRV Placement MILP (Ch 3)",
    "3.3b FAVAD Leakage & PRV Sweep (Ch 3)",
    "3.4 ToU Pump Scheduling MILP (Ch 4)",
    "3.4b Flat vs ToU & Startup Sweep (Ch 4)",
    "3.5 VSD Peak Shaving MILP (Ch 5)",
    "3.5b Demand-Charge Ratchet Sweep (Ch 5)",
    "3.6 Tank Level MPC (Ch 6)",
    "3.6b MPC vs Rule-Based & Noise (Ch 6)",
    "3.7 Sensor Placement MCLP (Ch 7)",
    "3.7b Budget Curve & N-1 Redundancy (Ch 7)",
    "3.8 Detention Basin Sizing NLP (Ch 8)",
    "3.8b Multi-Storm Detention & Pareto (Ch 8)",
    "3.9 WWTP Energy & Biogas CHP (Ch 9)",
    "3.9b Grid-Only vs CHP & Gas Storage (Ch 9)",
    "3.10 Water Main Renewal MILP (Ch 10)",
    "3.10b Budget Frontier vs Greedy (Ch 10)",
    "3.11 Stochastic Water Supply LP (Ch 11)",
    "3.11b CVaR Drought Risk & EVPI (Ch 11)",
    "3.12 Safe Pressure Shield QP (Ch 12)",
    "3.12b 24-Hour Safe RL Pump Episode (Ch 12)",
]
choice = st.sidebar.selectbox("Select Recipe", recipes, key="vol03_recipe")

if choice == "3.1 Water Network Audit (Ch 1)":
    junc_df, jb = load_or_upload_csv("v3_1_j", "vol03/veridia_water_junctions.csv", "Junctions CSV")
    pipes_df, pb = load_or_upload_csv("v3_1_p", "vol03/veridia_water_pipes.csv", "Pipes CSV")
    if st.button("Run Optimization", type="primary", key="run_v3_1"):
        _, rep = audit_water_network(junc_df, pipes_df)
        st.session_state["res::v3_1"] = (rep, jb + pb)
    if "res::v3_1" in st.session_state:
        rep, inp = st.session_state["res::v3_1"]
        render_solver_status_banner("ok" if rep.passed else "failed", label="Audit Status")
        render_scenario_comparison("v3_1", {"Demand (L/s)": rep.total_demand_ls, "Open Pipes": float(rep.open_pipe_count), "Sources": float(rep.source_count)})
        detail_df = pd.DataFrame([{"issue": i} for i in rep.issues]) if rep.issues else pd.DataFrame([{"issue": "None"}])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("3.1", "Volume 3", inp, "networkx", "ok" if rep.passed else "issues", rep.passed, {"total_demand_ls": rep.total_demand_ls}, detail_df)

elif choice == "3.1b Hydraulic Grade Line Profile (Ch 1)":
    junc_df, jb = load_or_upload_csv("v3_1b_j", "vol03/veridia_water_junctions.csv", "Junctions CSV")
    pipes_df, pb = load_or_upload_csv("v3_1b_p", "vol03/veridia_water_pipes.csv", "Pipes CSV")
    min_p = st.sidebar.slider("Min Pressure Flag (m)", 15.0, 40.0, 25.0, 1.0)
    if st.button("Run Optimization", type="primary", key="run_v3_1b"):
        prof = compute_hydraulic_profile(junc_df, pipes_df, min_pressure_threshold_m=min_p)
        st.session_state["res::v3_1b"] = (prof, jb + pb)
    if "res::v3_1b" in st.session_state:
        prof, inp = st.session_state["res::v3_1b"]
        render_solver_status_banner("ok", label="HGL Profile")
        render_scenario_comparison("v3_1b", {"Min Pressure (m)": prof.min_pressure_m, "Max Pressure (m)": prof.max_pressure_m, "Total Head Loss (m)": prof.total_head_loss_m})
        detail_df = pd.DataFrame([n.model_dump() for n in prof.nodes])
        st.plotly_chart(px.line(detail_df, x="node_id", y=["elevation_m", "hgl_m"], markers=True, title="Veridia Bay Elevation vs. Hydraulic Grade Line (m)"), use_container_width=True)
        render_export_bar("3.1b", "Volume 3", inp, "hazen-williams-bfs", "ok", len(prof.low_pressure_nodes) == 0, {"total_head_loss_m": prof.total_head_loss_m}, detail_df)

elif choice == "3.2 Discrete DN Pipe Sizing MILP (Ch 2)":
    pipes_df, pb = load_or_upload_csv("v3_2_p", "vol03/veridia_water_pipes.csv", "Pipes CSV")
    cat_df, cb = load_or_upload_csv("v3_2_c", "vol03/veridia_dn_catalog.csv", "DN Catalog CSV")
    max_hl = st.sidebar.slider("Max Total Head Loss (m)", 12.0, 60.0, 35.0, 2.0)
    if st.button("Run Optimization", type="primary", key="run_v3_2"):
        res = solve_discrete_pipe_sizing(pipes_df, cat_df, max_total_head_loss_m=max_hl, solver_cfg=solver_cfg)
        st.session_state["res::v3_2"] = (res, pb + cb)
    if "res::v3_2" in st.session_state:
        res, inp = st.session_state["res::v3_2"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_2", {"Total Annual Cost ($)": res.total_annual_cost_dollar, "Total Head Loss (m)": res.total_head_loss_m})
        detail_df = pd.DataFrame([s.model_dump() for s in res.selections])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("3.2", "Volume 3", inp, solver_cfg.backend, res.status, res.status == "optimal", {"total_annual_cost_dollar": res.total_annual_cost_dollar}, detail_df)

elif choice == "3.2b Continuous NLP & Head-Loss Pareto (Ch 2)":
    pipes_df, pb = load_or_upload_csv("v3_2b_p", "vol03/veridia_water_pipes.csv", "Pipes CSV")
    cat_df, cb = load_or_upload_csv("v3_2b_c", "vol03/veridia_dn_catalog.csv", "DN Catalog CSV")
    if st.button("Run Optimization", type="primary", key="run_v3_2b"):
        nlp = solve_continuous_pipe_sizing(pipes_df, max_total_head_loss_m=40.0)
        pareto = sweep_pipe_headloss_pareto(pipes_df, cat_df, solver_cfg=solver_cfg)
        st.session_state["res::v3_2b"] = (nlp, pareto, pb + cb)
    if "res::v3_2b" in st.session_state:
        nlp, pareto, inp = st.session_state["res::v3_2b"]
        render_solver_status_banner(nlp.status)
        render_scenario_comparison("v3_2b", {"NLP Total ($/yr)": nlp.total_annual_cost_dollar, "NLP Head Loss (m)": nlp.total_head_loss_m})
        detail_df = pd.DataFrame([p.model_dump() for p in pareto])
        st.plotly_chart(px.line(detail_df, x="capex_annual_dollar", y="opex_annual_dollar", text="max_head_loss_m", markers=True, title="Pipe Sizing CapEx vs. Pumping OpEx Pareto ($/yr)"), use_container_width=True)
        render_export_bar("3.2b", "Volume 3", inp, "scipy-slsqp+highs", nlp.status, True, {"nlp_total_dollar": nlp.total_annual_cost_dollar}, detail_df)

elif choice == "3.3 PRV Placement MILP (Ch 3)":
    z_df, zb = load_or_upload_csv("v3_3_z", "vol03/veridia_prv_zones.csv", "Zones CSV")
    p_df, pb = load_or_upload_csv("v3_3_p", "vol03/veridia_prv_candidates.csv", "PRV Candidates CSV")
    max_prvs = st.sidebar.slider("Max PRVs Allowed", 0, 5, 5, 1)
    if st.button("Run Optimization", type="primary", key="run_v3_3"):
        res = solve_prv_placement(z_df, p_df, _PRV_UPSTREAM_MAP, max_prvs=max_prvs, solver_cfg=solver_cfg)
        st.session_state["res::v3_3"] = (res, zb + pb)
    if "res::v3_3" in st.session_state:
        res, inp = st.session_state["res::v3_3"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_3", {"Avg Pressure Before (m)": res.avg_pressure_before_m, "Avg Pressure After (m)": res.avg_pressure_after_m, "PRV CapEx ($/yr)": res.annual_prv_capex_dollar})
        detail_df = pd.DataFrame([{"prv_id": k, "drop_m": v} for k, v in res.prv_setpoints_drop_m.items()]) if res.prv_setpoints_drop_m else pd.DataFrame([{"prv_id": "none", "drop_m": 0.0}])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("3.3", "Volume 3", inp, solver_cfg.backend, res.status, res.status == "optimal", {"avg_pressure_after_m": res.avg_pressure_after_m}, detail_df)

elif choice == "3.3b FAVAD Leakage & PRV Sweep (Ch 3)":
    z_df, zb = load_or_upload_csv("v3_3b_z", "vol03/veridia_prv_zones.csv", "Zones CSV")
    p_df, pb = load_or_upload_csv("v3_3b_p", "vol03/veridia_prv_candidates.csv", "PRV Candidates CSV")
    n1 = st.sidebar.slider("FAVAD Exponent N1", 0.5, 1.5, 1.15, 0.05)
    if st.button("Run Optimization", type="primary", key="run_v3_3b"):
        curve = sweep_prv_leakage_curve(z_df, p_df, _PRV_UPSTREAM_MAP, n1_exponent=n1, solver_cfg=solver_cfg)
        st.session_state["res::v3_3b"] = (curve, zb + pb)
    if "res::v3_3b" in st.session_state:
        curve, inp = st.session_state["res::v3_3b"]
        render_solver_status_banner("optimal")
        detail_df = pd.DataFrame([{"max_prvs": p.max_prvs, "avg_p_m": p.avg_pressure_after_m, "linear_leak_dollar": p.annual_leak_cost_after_dollar, "favad_leak_dollar": p.favad_leak_cost_after_dollar, "net_savings_dollar": p.annual_net_savings_dollar} for p in curve])
        st.plotly_chart(px.line(detail_df, x="max_prvs", y=["linear_leak_dollar", "favad_leak_dollar"], markers=True, title="Annual Leakage Cost: Linear MILP vs. FAVAD Power Law ($/yr)"), use_container_width=True)
        render_export_bar("3.3b", "Volume 3", inp, solver_cfg.backend, "optimal", True, {"best_net_savings": float(detail_df["net_savings_dollar"].max())}, detail_df)

elif choice == "3.4 ToU Pump Scheduling MILP (Ch 4)":
    p_df, pb = load_or_upload_csv("v3_4_p", "vol03/veridia_pumps_24h.csv", "Pumps CSV")
    prof_df, tb = load_or_upload_csv("v3_4_t", "vol03/veridia_tou_profile_24h.csv", "24h ToU Profile CSV")
    if st.button("Run Optimization", type="primary", key="run_v3_4"):
        res = solve_fixed_pump_tou_schedule(p_df, prof_df["tariff_dollar_kwh"].tolist(), prof_df["demand_m3h"].tolist(), v_init_m3=700.0, v_min_m3=250.0, v_max_m3=1800.0, solver_cfg=solver_cfg)
        st.session_state["res::v3_4"] = (res, pb + tb)
    if "res::v3_4" in st.session_state:
        res, inp = st.session_state["res::v3_4"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_4", {"Energy Cost ($)": res.total_energy_cost_dollar, "Startups": float(res.total_startups), "Energy (kWh)": res.total_kwh})
        st.plotly_chart(px.line(y=res.tank_volume_m3, title="24-Hour Tank Storage Trajectory (m3)", labels={"x": "Hour", "y": "Volume (m3)"}), use_container_width=True)
        detail_df = pd.DataFrame({"hour": list(range(len(prof_df))), **res.pump_on_matrix})
        render_export_bar("3.4", "Volume 3", inp, solver_cfg.backend, res.status, res.status == "optimal", {"energy_cost_dollar": res.total_energy_cost_dollar}, detail_df)

elif choice == "3.4b Flat vs ToU & Startup Sweep (Ch 4)":
    p_df, pb = load_or_upload_csv("v3_4b_p", "vol03/veridia_pumps_24h.csv", "Pumps CSV")
    prof_df, tb = load_or_upload_csv("v3_4b_t", "vol03/veridia_tou_profile_24h.csv", "24h ToU Profile CSV")
    if st.button("Run Optimization", type="primary", key="run_v3_4b"):
        cmp = compare_flat_vs_tou_pumping(p_df, prof_df["tariff_dollar_kwh"].tolist(), prof_df["demand_m3h"].tolist(), v_init_m3=700.0, v_min_m3=250.0, v_max_m3=1800.0, solver_cfg=solver_cfg)
        st.session_state["res::v3_4b"] = (cmp, pb + tb)
    if "res::v3_4b" in st.session_state:
        cmp, inp = st.session_state["res::v3_4b"]
        render_solver_status_banner(cmp.tou_result.status)
        render_scenario_comparison("v3_4b", {"Daily Savings ($)": cmp.daily_savings_dollar, "Annual Savings ($)": cmp.annual_savings_dollar, "Savings (%)": cmp.savings_pct})
        detail_df = pd.DataFrame([s.model_dump() for s in cmp.startup_sweep])
        st.plotly_chart(px.line(detail_df, x="startup_cost_dollar", y=["total_energy_cost_dollar", "total_startups"], markers=True, title="Startup Penalty Sensitivity: Energy Cost vs. Wear Cycles"), use_container_width=True)
        render_export_bar("3.4b", "Volume 3", inp, solver_cfg.backend, "optimal", True, {"annual_savings_dollar": cmp.annual_savings_dollar}, detail_df)

elif choice == "3.5 VSD Peak Shaving MILP (Ch 5)":
    curve_df, cb = load_or_upload_csv("v3_5_c", "vol03/veridia_vsd_curve.csv", "VSD Curve CSV")
    prof_df, tb = load_or_upload_csv("v3_5_t", "vol03/veridia_tou_profile_24h.csv", "24h ToU Profile CSV")
    dem_chg = st.sidebar.slider("Demand Charge ($/kW-day)", 0.0, 2.0, 0.65, 0.05)
    if st.button("Run Optimization", type="primary", key="run_v3_5"):
        res = solve_vsd_peak_shaving(curve_df, prof_df["tariff_dollar_kwh"].tolist(), prof_df["demand_m3h"].tolist(), v_init_m3=700.0, v_min_m3=250.0, v_max_m3=1800.0, demand_charge_dollar_kw_day=dem_chg, solver_cfg=solver_cfg)
        st.session_state["res::v3_5"] = (res, cb + tb)
    if "res::v3_5" in st.session_state:
        res, inp = st.session_state["res::v3_5"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_5", {"Total Cost ($)": res.total_cost_dollar, "Peak Power (kW)": res.peak_power_kw, "Demand Charge ($)": res.demand_charge_dollar})
        detail_df = pd.DataFrame({"hour": list(range(len(res.hourly_power_kw))), "power_kw": res.hourly_power_kw, "flow_m3h": res.hourly_flow_m3h})
        st.plotly_chart(px.bar(detail_df, x="hour", y="power_kw", title="VSD Hourly Power Draw (kW)"), use_container_width=True)
        render_export_bar("3.5", "Volume 3", inp, solver_cfg.backend, res.status, res.status == "optimal", {"total_cost_dollar": res.total_cost_dollar, "peak_power_kw": res.peak_power_kw}, detail_df)

elif choice == "3.5b Demand-Charge Ratchet Sweep (Ch 5)":
    curve_df, cb = load_or_upload_csv("v3_5b_c", "vol03/veridia_vsd_curve.csv", "VSD Curve CSV")
    prof_df, tb = load_or_upload_csv("v3_5b_t", "vol03/veridia_tou_profile_24h.csv", "24h ToU Profile CSV")
    if st.button("Run Optimization", type="primary", key="run_v3_5b"):
        sweep = sweep_vsd_demand_charge(curve_df, prof_df["tariff_dollar_kwh"].tolist(), prof_df["demand_m3h"].tolist(), v_init_m3=700.0, v_min_m3=250.0, v_max_m3=1800.0, solver_cfg=solver_cfg)
        st.session_state["res::v3_5b"] = (sweep, cb + tb)
    if "res::v3_5b" in st.session_state:
        sweep, inp = st.session_state["res::v3_5b"]
        render_solver_status_banner("optimal")
        detail_df = pd.DataFrame([p.model_dump() for p in sweep])
        st.plotly_chart(px.line(detail_df, x="demand_charge_dollar_kw_day", y="peak_power_kw", markers=True, title="Peak Power Ratchet Shaving vs. Demand Charge ($/kW-day)"), use_container_width=True)
        render_export_bar("3.5b", "Volume 3", inp, solver_cfg.backend, "optimal", True, {"min_peak_kw": float(detail_df["peak_power_kw"].min())}, detail_df)

elif choice == "3.6 Tank Level MPC (Ch 6)":
    prof_df, tb = load_or_upload_csv("v3_6_t", "vol03/veridia_tou_profile_24h.csv", "24h ToU Profile CSV")
    horizon = st.sidebar.slider("MPC Horizon (h)", 4, 24, 12, 2)
    if st.button("Run Optimization", type="primary", key="run_v3_6"):
        res = simulate_tank_mpc(700.0, prof_df["tariff_dollar_kwh"].tolist(), prof_df["demand_m3h"].tolist(), horizon=horizon, v_min_m3=250.0, v_max_m3=1600.0, v_target_m3=700.0, q_max_m3h=240.0)
        st.session_state["res::v3_6"] = (res, tb)
    if "res::v3_6" in st.session_state:
        res, inp = st.session_state["res::v3_6"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_6", {"Energy Cost ($)": res.total_energy_cost_dollar, "Min Tank (m3)": res.min_tank_volume_m3, "Max Tank (m3)": res.max_tank_volume_m3})
        detail_df = pd.DataFrame({"hour": list(range(len(res.pump_flow_m3h))), "pump_flow_m3h": res.pump_flow_m3h, "tank_volume_m3": res.tank_volume_m3[:-1]})
        st.plotly_chart(px.line(detail_df, x="hour", y="tank_volume_m3", title="Closed-Loop Tank Volume (m3)"), use_container_width=True)
        render_export_bar("3.6", "Volume 3", inp, "scipy-highs", res.status, True, {"energy_cost_dollar": res.total_energy_cost_dollar}, detail_df)

elif choice == "3.6b MPC vs Rule-Based & Noise (Ch 6)":
    prof_df, tb = load_or_upload_csv("v3_6b_t", "vol03/veridia_tou_profile_24h.csv", "24h ToU Profile CSV")
    bias = st.sidebar.slider("Demand Forecast Bias (%)", 0.0, 20.0, 10.0, 2.0)
    if st.button("Run Optimization", type="primary", key="run_v3_6b"):
        cmp = compare_tank_mpc_vs_rule_based(700.0, prof_df["tariff_dollar_kwh"].tolist(), prof_df["demand_m3h"].tolist(), v_min_m3=250.0, v_max_m3=1600.0, v_target_m3=700.0, q_max_m3h=240.0, forecast_bias_pct=bias)
        st.session_state["res::v3_6b"] = (cmp, tb)
    if "res::v3_6b" in st.session_state:
        cmp, inp = st.session_state["res::v3_6b"]
        render_solver_status_banner("optimal")
        render_scenario_comparison("v3_6b", {"Rule-Based ($)": cmp.rule_based_cost_dollar, "MPC Perfect ($)": cmp.mpc_perfect.total_energy_cost_dollar, "Perfect Savings (%)": cmp.perfect_savings_pct})
        detail_df = pd.DataFrame({"hour": list(range(len(cmp.rule_based_volumes_m3))), "rule_based_m3": cmp.rule_based_volumes_m3, "mpc_perfect_m3": cmp.mpc_perfect.tank_volume_m3, "mpc_noisy_m3": cmp.mpc_noisy.tank_volume_m3})
        st.plotly_chart(px.line(detail_df, x="hour", y=["rule_based_m3", "mpc_perfect_m3", "mpc_noisy_m3"], title="Tank Level: SCADA Rule-Based vs. MPC (Perfect & Biased Forecast)"), use_container_width=True)
        render_export_bar("3.6b", "Volume 3", inp, "scipy-highs", "optimal", True, {"noisy_savings_pct": cmp.noisy_savings_pct}, detail_df)

elif choice == "3.7 Sensor Placement MCLP (Ch 7)":
    ev_df, eb = load_or_upload_csv("v3_7_e", "vol03/veridia_sensor_events.csv", "Events CSV")
    st_df, sb = load_or_upload_csv("v3_7_s", "vol03/veridia_sensor_sites.csv", "Sites CSV")
    cv_df, cb = load_or_upload_csv("v3_7_c", "vol03/veridia_sensor_coverage.csv", "Coverage CSV")
    budget = st.sidebar.slider("Sensor Budget ($)", 25_000.0, 150_000.0, 75_000.0, 5_000.0)
    if st.button("Run Optimization", type="primary", key="run_v3_7"):
        res = solve_sensor_placement_mclp(ev_df, st_df, _load_cov_map(cv_df), budget_dollar=budget, solver_cfg=solver_cfg)
        st.session_state["res::v3_7"] = (res, eb + sb + cb)
    if "res::v3_7" in st.session_state:
        res, inp = st.session_state["res::v3_7"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_7", {"Coverage (%)": res.coverage_pct, "Total Cost ($)": res.total_cost_dollar, "Selected": float(len(res.selected_sites))})
        detail_df = pd.DataFrame([{"selected_site": s} for s in res.selected_sites])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("3.7", "Volume 3", inp, solver_cfg.backend, res.status, res.status == "optimal", {"coverage_pct": res.coverage_pct}, detail_df)

elif choice == "3.7b Budget Curve & N-1 Redundancy (Ch 7)":
    ev_df, eb = load_or_upload_csv("v3_7b_e", "vol03/veridia_sensor_events.csv", "Events CSV")
    st_df, sb = load_or_upload_csv("v3_7b_s", "vol03/veridia_sensor_sites.csv", "Sites CSV")
    cv_df, cb = load_or_upload_csv("v3_7b_c", "vol03/veridia_sensor_coverage.csv", "Coverage CSV")
    if st.button("Run Optimization", type="primary", key="run_v3_7b"):
        curve = sweep_sensor_budget_curve(ev_df, st_df, _load_cov_map(cv_df), solver_cfg=solver_cfg)
        st.session_state["res::v3_7b"] = (curve, eb + sb + cb)
    if "res::v3_7b" in st.session_state:
        curve, inp = st.session_state["res::v3_7b"]
        render_solver_status_banner("optimal")
        detail_df = pd.DataFrame([{"budget_dollar": p.budget_dollar, "coverage_pct": p.coverage_pct, "n1_redundant_pct": p.n1_redundant_pct, "sensors": p.sensor_count} for p in curve])
        st.plotly_chart(px.line(detail_df, x="budget_dollar", y=["coverage_pct", "n1_redundant_pct"], markers=True, title="Sensor Budget vs. Primary & N-1 Redundant Coverage (%)"), use_container_width=True)
        render_export_bar("3.7b", "Volume 3", inp, solver_cfg.backend, "optimal", True, {"max_n1_pct": float(detail_df["n1_redundant_pct"].max())}, detail_df)

elif choice == "3.8 Detention Basin Sizing NLP (Ch 8)":
    cap = st.sidebar.slider("Max Outflow Cap (m3/s)", 1.0, 2.5, 1.4, 0.1)
    inflow = [0.2 + 2.6 * math.exp(-((t - 7) ** 2) / 9.0) for t in range(24)]
    if st.button("Run Optimization", type="primary", key="run_v3_8"):
        res = solve_detention_basin_sizing(inflow, dt_min=5.0, max_outflow_cap_m3s=cap, max_depth_m=2.5)
        st.session_state["res::v3_8"] = (res, json.dumps({"cap": cap}).encode("utf-8"))
    if "res::v3_8" in st.session_state:
        res, inp = st.session_state["res::v3_8"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_8", {"Basin Area (m2)": res.basin_area_m2, "Max Storage (m3)": res.max_storage_m3, "Estimated Cost ($)": res.estimated_cost_dollar})
        fig = go.Figure()
        fig.add_trace(go.Scatter(name="Inflow (m3/s)", y=inflow))
        fig.add_trace(go.Scatter(name="Outflow (m3/s)", y=res.outflow_hydrograph_m3s))
        fig.add_hline(y=cap, line_dash="dash", line_color="red", annotation_text="Outflow Cap")
        fig.update_layout(title="Stormwater Hydrograph Attenuation")
        st.plotly_chart(fig, use_container_width=True)
        detail_df = pd.DataFrame({"step": list(range(len(inflow))), "inflow_m3s": inflow, "outflow_m3s": res.outflow_hydrograph_m3s, "storage_m3": res.storage_m3})
        render_export_bar("3.8", "Volume 3", inp, "scipy-SLSQP", res.status, res.peak_outflow_m3s <= cap + 0.05, {"basin_area_m2": res.basin_area_m2}, detail_df)

elif choice == "3.8b Multi-Storm Detention & Pareto (Ch 8)":
    st_df, sb = load_or_upload_csv("v3_8b_s", "vol03/veridia_design_storms.csv", "Design Storms CSV")
    cap = st.sidebar.slider("Governing Outflow Cap (m3/s)", 1.3, 2.8, 1.8, 0.1)
    if st.button("Run Optimization", type="primary", key="run_v3_8b"):
        storms = {"10yr": st_df["storm_10yr_m3s"].tolist(), "50yr": st_df["storm_50yr_m3s"].tolist(), "100yr": st_df["storm_100yr_m3s"].tolist()}
        res = solve_multi_storm_detention(storms, max_outflow_cap_m3s=cap, max_depth_m=2.5)
        pareto = sweep_outflow_cap_pareto(storms)
        st.session_state["res::v3_8b"] = (res, pareto, sb)
    if "res::v3_8b" in st.session_state:
        res, pareto, inp = st.session_state["res::v3_8b"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_8b", {"Area (m2)": res.basin_area_m2, "Storage (m3)": res.governing_storage_m3, "Cost ($)": res.estimated_cost_dollar})
        detail_df = pd.DataFrame([p.model_dump() for p in pareto])
        st.plotly_chart(px.line(detail_df, x="max_outflow_cap_m3s", y="estimated_cost_dollar", markers=True, title="Flood-Defense Outflow Cap vs. Basin CapEx ($)"), use_container_width=True)
        render_export_bar("3.8b", "Volume 3", inp, "scipy-SLSQP", res.status, True, {"cost_dollar": res.estimated_cost_dollar}, detail_df)

elif choice == "3.9 WWTP Energy & Biogas CHP (Ch 9)":
    df_w, wb = load_or_upload_csv("v3_9_w", "vol03/veridia_wwtp_24h.csv", "WWTP 24h CSV")
    dew_h = st.sidebar.slider("Daily Dewatering Hours", 2.0, 10.0, 8.0, 1.0)
    if st.button("Run Optimization", type="primary", key="run_v3_9"):
        res = solve_wwtp_energy_dispatch(df_w["tariff_dollar_kwh"].tolist(), df_w["oxygen_req_kg_h"].tolist(), df_w["base_load_kw"].tolist(), df_w["biogas_prod_m3_h"].tolist(), dewater_hours_req=dew_h, solver_cfg=solver_cfg)
        st.session_state["res::v3_9"] = (res, wb)
    if "res::v3_9" in st.session_state:
        res, inp = st.session_state["res::v3_9"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_9", {"Grid Cost ($)": res.grid_cost_dollar, "Grid kWh": res.total_grid_kwh, "CHP Offset kWh": res.total_chp_kwh})
        detail_df = pd.DataFrame({"hour": list(range(len(res.grid_import_kw))), "grid_kw": res.grid_import_kw, "chp_kw": res.chp_dispatch_kw})
        st.plotly_chart(px.area(detail_df.melt(id_vars="hour"), x="hour", y="value", color="variable", title="Southport WWTP Grid vs. Biogas CHP Dispatch (kW)"), use_container_width=True)
        render_export_bar("3.9", "Volume 3", inp, solver_cfg.backend, res.status, res.status == "optimal", {"grid_cost_dollar": res.grid_cost_dollar}, detail_df)

elif choice == "3.9b Grid-Only vs CHP & Gas Storage (Ch 9)":
    df_w, wb = load_or_upload_csv("v3_9b_w", "vol03/veridia_wwtp_24h.csv", "WWTP 24h CSV")
    if st.button("Run Optimization", type="primary", key="run_v3_9b"):
        cmp = compare_wwtp_with_and_without_chp(df_w["tariff_dollar_kwh"].tolist(), df_w["oxygen_req_kg_h"].tolist(), df_w["base_load_kw"].tolist(), df_w["biogas_prod_m3_h"].tolist(), solver_cfg=solver_cfg)
        st.session_state["res::v3_9b"] = (cmp, wb)
    if "res::v3_9b" in st.session_state:
        cmp, inp = st.session_state["res::v3_9b"]
        render_solver_status_banner(cmp.with_chp.status)
        render_scenario_comparison("v3_9b", {"Daily Savings ($)": cmp.daily_savings_dollar, "Annual Savings ($)": cmp.annual_savings_dollar, "CO2 Avoided (kg/d)": cmp.co2_avoided_kg_day})
        detail_df = pd.DataFrame([p.model_dump() for p in cmp.storage_sweep])
        st.plotly_chart(px.line(detail_df, x="biogas_max_m3", y="grid_cost_dollar", markers=True, title="Biogas Holder Size vs. Daily Grid Cost ($)"), use_container_width=True)
        render_export_bar("3.9b", "Volume 3", inp, solver_cfg.backend, "optimal", True, {"annual_savings_dollar": cmp.annual_savings_dollar}, detail_df)

elif choice == "3.10 Water Main Renewal MILP (Ch 10)":
    mains_df, mb = load_or_upload_csv("v3_10_m", "vol03/veridia_renewal_mains.csv", "Water Mains CSV")
    budget = st.sidebar.slider("Annual Renewal Budget ($)", 250_000.0, 800_000.0, 450_000.0, 50_000.0)
    if st.button("Run Optimization", type="primary", key="run_v3_10"):
        res = solve_water_main_renewal(mains_df, annual_budget_dollar=budget, horizon_years=10, solver_cfg=solver_cfg)
        st.session_state["res::v3_10"] = (res, mb)
    if "res::v3_10" in st.session_state:
        res, inp = st.session_state["res::v3_10"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_10", {"Total Spend ($)": res.total_spend_dollar, "Risk Reduction (%)": res.risk_reduction_pct})
        detail_df = pd.DataFrame([s.model_dump() for s in res.schedule]) if res.schedule else pd.DataFrame([{"note": "none"}])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("3.10", "Volume 3", inp, solver_cfg.backend, res.status, res.status == "optimal", {"risk_reduction_pct": res.risk_reduction_pct}, detail_df)

elif choice == "3.10b Budget Frontier vs Greedy (Ch 10)":
    mains_df, mb = load_or_upload_csv("v3_10b_m", "vol03/veridia_renewal_mains.csv", "Water Mains CSV")
    if st.button("Run Optimization", type="primary", key="run_v3_10b"):
        pts = sweep_renewal_budget_frontier(mains_df, solver_cfg=solver_cfg)
        st.session_state["res::v3_10b"] = (pts, mb)
    if "res::v3_10b" in st.session_state:
        pts, inp = st.session_state["res::v3_10b"]
        render_solver_status_banner("optimal")
        detail_df = pd.DataFrame([p.model_dump() for p in pts])
        st.plotly_chart(px.line(detail_df, x="annual_budget_dollar", y=["risk_reduction_pct", "greedy_risk_reduction_pct"], markers=True, title="10-Year Break-Risk Reduction: MILP Optimal vs. Greedy (%)"), use_container_width=True)
        render_export_bar("3.10b", "Volume 3", inp, solver_cfg.backend, "optimal", True, {"max_milp_adv_dollar": float(detail_df["milp_advantage_dollar"].max())}, detail_df)

elif choice == "3.11 Stochastic Water Supply LP (Ch 11)":
    src_df, sb = load_or_upload_csv("v3_11_src", "vol03/veridia_water_sources.csv", "Sources CSV")
    sc_df, scb = load_or_upload_csv("v3_11_sc", "vol03/veridia_supply_scenarios.csv", "Scenarios CSV")
    if st.button("Run Optimization", type="primary", key="run_v3_11"):
        res = solve_stochastic_water_supply(src_df, sc_df, solver_cfg=solver_cfg)
        st.session_state["res::v3_11"] = (res, sb + scb)
    if "res::v3_11" in st.session_state:
        res, inp = st.session_state["res::v3_11"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_11", {"Expected Cost ($)": res.expected_total_cost_dollar, "VSS Savings ($)": res.vss_savings_dollar, "Shortfall (ML)": res.expected_shortfall_ml})
        detail_df = pd.DataFrame([{"source_id": k, "committed_ml": v} for k, v in res.committed_capacity_ml.items()])
        st.plotly_chart(px.bar(detail_df, x="source_id", y="committed_ml", title="Committed Bulk Water Source Capacity (ML)"), use_container_width=True)
        render_export_bar("3.11", "Volume 3", inp, solver_cfg.backend, res.status, res.status == "optimal", {"vss_savings_dollar": res.vss_savings_dollar}, detail_df)

elif choice == "3.11b CVaR Drought Risk & EVPI (Ch 11)":
    src_df, sb = load_or_upload_csv("v3_11b_src", "vol03/veridia_water_sources.csv", "Sources CSV")
    sc_df, scb = load_or_upload_csv("v3_11b_sc", "vol03/veridia_supply_scenarios.csv", "Scenarios CSV")
    lam = st.sidebar.slider("Risk Weight (lambda)", 0.0, 1.0, 0.5, 0.1)
    if st.button("Run Optimization", type="primary", key="run_v3_11b"):
        res = solve_cvar_water_supply(src_df, sc_df, risk_weight_lambda=lam, solver_cfg=solver_cfg)
        frontier = sweep_supply_risk_frontier(src_df, sc_df, solver_cfg=solver_cfg)
        st.session_state["res::v3_11b"] = (res, frontier, sb + scb)
    if "res::v3_11b" in st.session_state:
        res, frontier, inp = st.session_state["res::v3_11b"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v3_11b", {"Expected Cost ($)": res.expected_total_cost_dollar, "CVaR_80 Tail ($)": res.cvar_tail_cost_dollar, "EVPI ($)": res.evpi_dollar})
        detail_df = pd.DataFrame([{"lambda": f.risk_weight_lambda, "expected_cost": f.expected_total_cost_dollar, "cvar_cost": f.cvar_tail_cost_dollar, "total_ml": f.total_committed_ml} for f in frontier])
        st.plotly_chart(px.line(detail_df, x="expected_cost", y="cvar_cost", text="lambda", markers=True, title="Expected Cost vs. Drought CVaR_80 Tail Risk ($)"), use_container_width=True)
        render_export_bar("3.11b", "Volume 3", inp, solver_cfg.backend, res.status, res.status == "optimal", {"evpi_dollar": res.evpi_dollar}, detail_df)

elif choice == "3.12 Safe Pressure Shield QP (Ch 12)":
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

elif choice == "3.12b 24-Hour Safe RL Pump Episode (Ch 12)":
    ep_df, eb = load_or_upload_csv("v3_12b_e", "vol03/veridia_rl_pump_episode_24h.csv", "RL Pump Episode CSV")
    if st.button("Run Optimization", type="primary", key="run_v3_12b"):
        res = simulate_pressure_shield_episode(
            demands_m3h=ep_df["demand_m3h"].tolist(),
            raw_rl_flows_m3h=ep_df[["raw_p1_m3h", "raw_p2_m3h"]].values.tolist(),
            min_pump_m3h=[15.0, 15.0],
            max_pump_m3h=[115.0, 115.0],
            v_init_m3=550.0,
            v_min_m3=250.0,
            v_max_m3=1100.0,
            time_labels=ep_df["time_label"].tolist(),
        )
        st.session_state["res::v3_12b"] = (res, eb)
    if "res::v3_12b" in st.session_state:
        res, inp = st.session_state["res::v3_12b"]
        render_solver_status_banner("optimal")
        render_scenario_comparison("v3_12b", {"Unshielded Pressure Viols": float(res.unshielded_pressure_violations), "Shielded Pressure Viols": float(res.shielded_pressure_violations), "Shield Triggers": float(res.shield_trigger_count)})
        detail_df = pd.DataFrame([{"time": r.time_label, "raw_total_m3h": r.raw_total_m3h, "safe_total_m3h": r.safe_total_m3h, "min_req_m3h": r.min_required_m3h} for r in res.records])
        st.plotly_chart(px.line(detail_df, x="time", y=["raw_total_m3h", "safe_total_m3h", "min_req_m3h"], markers=True, title="24-Hour Eastway Station: Raw RL vs. QP-Shielded Safe Flow (m3/h)"), use_container_width=True)
        render_export_bar("3.12b", "Volume 3", inp, "scipy-SLSQP", "optimal", res.shielded_pressure_violations == 0, {"shield_triggers": res.shield_trigger_count}, detail_df, safety_shield_intervened=res.shield_trigger_count > 0)
