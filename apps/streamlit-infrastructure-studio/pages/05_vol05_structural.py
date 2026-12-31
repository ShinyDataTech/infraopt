"""Volume 5: Structural & Building Systems Optimization Studio."""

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
from infraopt.structural.recipes.cost_carbon_pareto import (  # noqa: E402
    solve_structural_cost_carbon_pareto,
)
from infraopt.structural.recipes.envelope_retrofit import (  # noqa: E402
    solve_envelope_retrofit_portfolio,
)
from infraopt.structural.recipes.frame_audit import audit_2d_truss  # noqa: E402
from infraopt.structural.recipes.heat_pump_storage import solve_heat_pump_storage  # noqa: E402
from infraopt.structural.recipes.hvac_mpc import simulate_hvac_mpc  # noqa: E402
from infraopt.structural.recipes.rc_beam_nlp import solve_rc_beam_sizing  # noqa: E402
from infraopt.structural.recipes.rc_calibration import calibrate_1r1c_zone  # noqa: E402
from infraopt.structural.recipes.safe_building_shield import (  # noqa: E402
    project_safe_hvac_control,
)
from infraopt.structural.recipes.seismic_retrofit import (  # noqa: E402
    solve_seismic_retrofit_portfolio,
)
from infraopt.structural.recipes.steel_catalog_milp import solve_steel_catalog_milp  # noqa: E402
from infraopt.structural.recipes.stochastic_weather import (  # noqa: E402
    solve_stochastic_building_dispatch,
)
from infraopt.structural.recipes.truss_sizing_lp import solve_truss_sizing_lp  # noqa: E402

st.set_page_config(page_title="Vol 5 · Structural", layout="wide")
st.title("Volume 5: Structural & Building Systems (`infraopt-structural`)")

solver_cfg = render_solver_config_sidebar("vol05")
recipes = [
    "5.1 2D Truss Maxwell Audit",
    "5.2 Truss Sizing LP",
    "5.3 Steel Catalog MILP",
    "5.4 RC Beam Sizing NLP",
    "5.5 Cost-Carbon Pareto (NSGA-II)",
    "5.6 Seismic Retrofit MILP",
    "5.7 1R1C Thermal Calibration",
    "5.8 HVAC Pre-Cooling MPC",
    "5.9 Heat Pump + Buffer Tank",
    "5.10 Envelope Retrofit MILP",
    "5.11 Stochastic Weather Dispatch",
    "5.12 Safe Building Shield (QP)",
]
choice = st.sidebar.selectbox("Select Recipe", recipes, key="vol05_recipe")

nodes_df, nb = load_or_upload_csv("v5_n", "vol05/truss_nodes.csv", "Truss Nodes CSV")
members_df, mb = load_or_upload_csv("v5_m", "vol05/truss_members.csv", "Truss Members CSV")

if choice == "5.1 2D Truss Maxwell Audit":
    if st.button("Run Optimization", type="primary", key="run_v5_1"):
        _, rep = audit_2d_truss(nodes_df, members_df)
        st.session_state["res::v5_1"] = (rep, nb + mb)
    if "res::v5_1" in st.session_state:
        rep, inp = st.session_state["res::v5_1"]
        render_solver_status_banner("ok" if rep.passed else "failed", label="Stability Audit")
        render_scenario_comparison("v5_1", {"Maxwell Index": float(rep.maxwell_index), "Members": float(rep.member_count), "Reactions": float(rep.reaction_count)})
        detail_df = pd.DataFrame([{"stability_class": rep.stability_class, "passed": rep.passed}])
        render_export_bar("5.1", "Volume 5", inp, "networkx", "ok" if rep.passed else "issues", rep.passed, {"maxwell_index": rep.maxwell_index}, detail_df)

elif choice == "5.2 Truss Sizing LP":
    stress = st.sidebar.slider("Allowable Stress (MPa)", 150.0, 350.0, 250.0, 10.0)
    if st.button("Run Optimization", type="primary", key="run_v5_2"):
        res = solve_truss_sizing_lp(nodes_df, members_df, allowable_stress_mpa=stress)
        st.session_state["res::v5_2"] = (res, nb + mb)
    if "res::v5_2" in st.session_state:
        res, inp = st.session_state["res::v5_2"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v5_2", {"Total Mass (kg)": res.total_mass_kg})
        detail_df = pd.DataFrame([{"member_id": k, "area_mm2": v, "force_kn": res.member_forces_kn[k], "util_pct": res.member_utilization_pct[k]} for k, v in res.member_areas_mm2.items()])
        st.plotly_chart(px.bar(detail_df, x="member_id", y="area_mm2", title="Optimal Member Areas (mm2)"), use_container_width=True)
        render_export_bar("5.2", "Volume 5", inp, "scipy-highs", res.status, res.status == "optimal", {"total_mass_kg": res.total_mass_kg}, detail_df)

elif choice == "5.3 Steel Catalog MILP":
    cat_df, cb = load_or_upload_csv("v5_3_c", "vol05/steel_catalog.csv", "Steel Catalog CSV")
    if st.button("Run Optimization", type="primary", key="run_v5_3"):
        res = solve_steel_catalog_milp(nodes_df, members_df, cat_df, solver_cfg=solver_cfg)
        st.session_state["res::v5_3"] = (res, nb + mb + cb)
    if "res::v5_3" in st.session_state:
        res, inp = st.session_state["res::v5_3"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v5_3", {"Total Mass (kg)": res.total_mass_kg, "Carbon (kgCO2e)": res.total_embodied_carbon_kgco2e})
        detail_df = pd.DataFrame([p.model_dump() for p in res.plans])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("5.3", "Volume 5", inp, solver_cfg.backend, res.status, res.status == "optimal", {"total_mass_kg": res.total_mass_kg}, detail_df)

elif choice == "5.4 RC Beam Sizing NLP":
    moment = st.sidebar.slider("Factored Moment (kNm)", 100.0, 500.0, 280.0, 20.0)
    cw = st.sidebar.slider("Carbon Weight", 0.0, 1.0, 0.3, 0.1)
    if st.button("Run Optimization", type="primary", key="run_v5_4"):
        res = solve_rc_beam_sizing(factored_moment_knm=moment, carbon_weight=cw)
        st.session_state["res::v5_4"] = (res, json.dumps({"moment": moment, "cw": cw}).encode("utf-8"))
    if "res::v5_4" in st.session_state:
        res, inp = st.session_state["res::v5_4"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v5_4", {"Total Depth (mm)": res.total_depth_mm, "Cost (NZD/m)": res.cost_nzd_per_m, "Carbon (kgCO2e/m)": res.carbon_kgco2e_per_m})
        detail_df = pd.DataFrame([res.model_dump()])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("5.4", "Volume 5", inp, "scipy-SLSQP", res.status, res.status == "optimal", {"cost_nzd_per_m": res.cost_nzd_per_m, "carbon_kgco2e_per_m": res.carbon_kgco2e_per_m}, detail_df)

elif choice == "5.5 Cost-Carbon Pareto (NSGA-II)":
    pop = st.sidebar.slider("Population Size", 30, 100, 50, 10)
    gens = st.sidebar.slider("Generations", 15, 60, 25, 5)
    if st.button("Run Optimization", type="primary", key="run_v5_5"):
        res = solve_structural_cost_carbon_pareto(pop_size=pop, n_gen=gens, seed=42)
        st.session_state["res::v5_5"] = (res, f"{pop}:{gens}".encode())
    if "res::v5_5" in st.session_state:
        res, inp = st.session_state["res::v5_5"]
        render_solver_status_banner(res.status)
        detail_df = pd.DataFrame({"cost_nzd_m2": res.costs_nzd_m2, "carbon_kgco2e_m2": res.carbon_kgco2e_m2, "span_m": res.spans_m, "depth_mm": res.depths_mm})
        if not detail_df.empty:
            st.plotly_chart(px.scatter(detail_df, x="cost_nzd_m2", y="carbon_kgco2e_m2", hover_data=["span_m", "depth_mm"], title="Structural Grid Cost vs. Carbon Pareto"), use_container_width=True)
        render_export_bar("5.5", "Volume 5", inp, "pymoo-NSGA2", res.status, res.pareto_count > 0, {"knee_cost_nzd_m2": res.knee_cost_nzd_m2}, detail_df)

elif choice == "5.6 Seismic Retrofit MILP":
    b_df, bb = load_or_upload_csv("v5_6_b", "vol05/seismic_buildings.csv", "Seismic Buildings CSV")
    budget = st.sidebar.slider("Annual Budget (NZD)", 500_000.0, 1_500_000.0, 750_000.0, 50_000.0)
    if st.button("Run Optimization", type="primary", key="run_v5_6"):
        res = solve_seismic_retrofit_portfolio(b_df, annual_budget_nzd=budget, horizon_years=6, solver_cfg=solver_cfg)
        st.session_state["res::v5_6"] = (res, bb)
    if "res::v5_6" in st.session_state:
        res, inp = st.session_state["res::v5_6"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v5_6", {"Total Spend (NZD)": res.total_spend_nzd, "Risk Reduction (%)": res.risk_reduction_pct})
        detail_df = pd.DataFrame([s.model_dump() for s in res.schedule]) if res.schedule else pd.DataFrame([{"note": "none"}])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("5.6", "Volume 5", inp, solver_cfg.backend, res.status, res.status == "optimal", {"risk_reduction_pct": res.risk_reduction_pct}, detail_df)

elif choice == "5.7 1R1C Thermal Calibration":
    t_obs = [21.0, 21.1, 21.4, 21.8, 22.0, 21.9, 21.6, 21.3]
    t_out = [12.0, 14.0, 18.0, 23.0, 26.0, 24.0, 20.0, 16.0]
    q_sol = [0.0, 2.0, 6.0, 12.0, 10.0, 4.0, 0.0, 0.0]
    q_int = [2.0, 2.0, 8.0, 10.0, 10.0, 6.0, 2.0, 2.0]
    q_hvac = [0.0, -5.0, -10.0, -15.0, -12.0, -4.0, 0.0, 0.0]
    if st.button("Run Optimization", type="primary", key="run_v5_7"):
        res = calibrate_1r1c_zone(t_obs, t_out, q_sol, q_int, q_hvac)
        st.session_state["res::v5_7"] = (res, json.dumps({"t_obs": t_obs}).encode("utf-8"))
    if "res::v5_7" in st.session_state:
        res, inp = st.session_state["res::v5_7"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v5_7", {"R_eff (C/kW)": res.r_eff_c_per_kw, "C_eff (kWh/C)": res.c_eff_kwh_per_c, "Train RMSE (C)": res.train_rmse_c})
        detail_df = pd.DataFrame({"hour": list(range(len(t_obs))), "measured_c": t_obs, "predicted_c": res.predicted_temp_c})
        st.plotly_chart(px.line(detail_df.melt(id_vars="hour"), x="hour", y="value", color="variable", title="1R1C Calibration Fit"), use_container_width=True)
        render_export_bar("5.7", "Volume 5", inp, "scipy-trf", res.status, True, {"train_rmse_c": res.train_rmse_c}, detail_df)

elif choice == "5.8 HVAC Pre-Cooling MPC":
    horizon = st.sidebar.slider("MPC Horizon (h)", 4, 12, 8, 1)
    if st.button("Run Optimization", type="primary", key="run_v5_8"):
        res = simulate_hvac_mpc(22.0, [14.0, 17.0, 22.0, 27.0, 29.0, 26.0, 21.0, 17.0], [0.0, 3.0, 9.0, 14.0, 12.0, 5.0, 1.0, 0.0], [2.0, 4.0, 9.0, 11.0, 10.0, 7.0, 3.0, 2.0], [0.10, 0.12, 0.22, 0.38, 0.42, 0.32, 0.16, 0.10], [20.0] * 8, [24.0] * 8, horizon=horizon)
        st.session_state["res::v5_8"] = (res, f"h:{horizon}".encode())
    if "res::v5_8" in st.session_state:
        res, inp = st.session_state["res::v5_8"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v5_8", {"Energy Cost (NZD)": res.total_energy_cost_nzd, "Max Violation (C)": res.max_comfort_violation_c})
        detail_df = pd.DataFrame({"hour": list(range(len(res.cooling_elec_kw))), "zone_temp_c": res.zone_temp_c[:-1], "cooling_kw": res.cooling_elec_kw})
        st.plotly_chart(px.line(detail_df, x="hour", y="zone_temp_c", title="Zone Temperature Trajectory (°C)"), use_container_width=True)
        render_export_bar("5.8", "Volume 5", inp, "scipy-highs", res.status, True, {"energy_cost_nzd": res.total_energy_cost_nzd}, detail_df)

elif choice == "5.9 Heat Pump + Buffer Tank":
    if st.button("Run Optimization", type="primary", key="run_v5_9"):
        res = solve_heat_pump_storage([40.0, 35.0, 60.0, 75.0, 50.0, 35.0], [20.0] * 6, [0.10, 0.10, 0.32, 0.36, 0.15, 0.10], [3.0, 3.1, 3.4, 3.6, 3.3, 3.0], solver_cfg=solver_cfg)
        st.session_state["res::v5_9"] = (res, b"hp_default")
    if "res::v5_9" in st.session_state:
        res, inp = st.session_state["res::v5_9"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v5_9", {"Total Cost (NZD)": res.total_cost_nzd, "Peak Site Load (kW)": res.peak_site_kw})
        detail_df = pd.DataFrame({"hour": list(range(len(res.hp_elec_kw))), "hp_elec_kw": res.hp_elec_kw, "tank_kwh_th": res.tank_energy_kwh_th[:-1]})
        st.plotly_chart(px.bar(detail_df, x="hour", y="hp_elec_kw", title="Heat Pump Electrical Dispatch (kW)"), use_container_width=True)
        render_export_bar("5.9", "Volume 5", inp, solver_cfg.backend, res.status, res.status == "optimal", {"total_cost_nzd": res.total_cost_nzd}, detail_df)

elif choice == "5.10 Envelope Retrofit MILP":
    em_df, eb = load_or_upload_csv("v5_10_e", "vol05/envelope_measures.csv", "Envelope Measures CSV")
    budget = st.sidebar.slider("Capital Budget (NZD)", 100_000.0, 700_000.0, 350_000.0, 25_000.0)
    if st.button("Run Optimization", type="primary", key="run_v5_10"):
        res = solve_envelope_retrofit_portfolio(em_df, capital_budget_nzd=budget, solver_cfg=solver_cfg)
        st.session_state["res::v5_10"] = (res, eb)
    if "res::v5_10" in st.session_state:
        res, inp = st.session_state["res::v5_10"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v5_10", {"CapEx (NZD)": res.total_capex_nzd, "Annual Savings (NZD)": res.total_annual_savings_nzd, "CO2 Saved (t/yr)": res.total_annual_co2_t_saved})
        detail_df = pd.DataFrame([m.model_dump() for m in res.selected_measures]) if res.selected_measures else pd.DataFrame([{"note": "none"}])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("5.10", "Volume 5", inp, solver_cfg.backend, res.status, res.status == "optimal", {"payback_yr": res.simple_payback_yr}, detail_df)

elif choice == "5.11 Stochastic Weather Dispatch":
    wx_df, wb = load_or_upload_csv("v5_11_w", "vol05/weather_scenarios.csv", "Weather Scenarios CSV")
    if st.button("Run Optimization", type="primary", key="run_v5_11"):
        res = solve_stochastic_building_dispatch(wx_df, solver_cfg=solver_cfg)
        st.session_state["res::v5_11"] = (res, wb)
    if "res::v5_11" in st.session_state:
        res, inp = st.session_state["res::v5_11"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v5_11", {"Committed Precharge": res.committed_precharge_kwh_th, "VSS Savings (NZD)": res.vss_savings_nzd})
        detail_df = wx_df.copy()
        render_export_bar("5.11", "Volume 5", inp, solver_cfg.backend, res.status, res.status == "optimal", {"vss_savings_nzd": res.vss_savings_nzd}, detail_df)

elif choice == "5.12 Safe Building Shield (QP)":
    h1 = st.sidebar.slider("Raw HVAC 1 (kW)", 0.0, 110.0, 80.0, 5.0)
    h2 = st.sidebar.slider("Raw HVAC 2 (kW)", 0.0, 110.0, 70.0, 5.0)
    if st.button("Run Optimization", type="primary", key="run_v5_12"):
        res = project_safe_hvac_control([h1, h2], [10.0, 10.0], [100.0, 100.0], 120.0, 220.0)
        st.session_state["res::v5_12"] = (res, json.dumps({"h": [h1, h2]}).encode("utf-8"))
    if "res::v5_12" in st.session_state:
        res, inp = st.session_state["res::v5_12"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v5_12", {"Total Site Load (kW)": res.total_site_kw, "Intervention Norm (kW)": res.intervention_norm_kw})
        detail_df = pd.DataFrame({"unit": ["HVAC1", "HVAC2"], "raw_kw": res.raw_hvac_kw, "safe_kw": res.safe_hvac_kw})
        st.plotly_chart(px.bar(detail_df.melt(id_vars="unit"), x="unit", y="value", color="variable", barmode="group", title="Raw RL vs. Breaker-Safe HVAC Dispatch"), use_container_width=True)
        render_export_bar("5.12", "Volume 5", inp, "scipy-SLSQP", res.status, True, {"was_modified": res.was_modified}, detail_df, safety_shield_intervened=res.was_modified)
