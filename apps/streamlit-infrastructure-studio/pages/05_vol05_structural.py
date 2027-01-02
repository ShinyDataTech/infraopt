"""Volume 5: Structural & Building Systems Optimization Studio (24 Recipes)."""

import json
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
from infraopt.structural import (  # noqa: E402
    audit_2d_truss,
    calibrate_1r1c_zone,
    compare_continuous_vs_discrete_steel,
    compare_hvac_mpc_vs_thermostat,
    compare_structural_grid_systems,
    compute_truss_stiffness_and_reactions,
    project_safe_hvac_control,
    simulate_building_shield_episode,
    simulate_hvac_mpc,
    solve_cvar_building_dispatch,
    solve_envelope_retrofit_portfolio,
    solve_heat_pump_storage,
    solve_rc_beam_sizing,
    solve_seismic_retrofit_portfolio,
    solve_steel_catalog_milp,
    solve_stochastic_building_dispatch,
    solve_structural_cost_carbon_pareto,
    solve_truss_sizing_lp,
    sweep_envelope_budget_and_carbon_pareto,
    sweep_heat_pump_tank_and_demand_charge,
    sweep_rc_beam_cost_carbon,
    sweep_seismic_budget_frontier,
    sweep_truss_stress_and_depth,
    sweep_weather_risk_frontier,
    validate_1r1c_and_precool_sensitivity,
)

st.set_page_config(page_title="Vol 5 · Structural", layout="wide")
st.title("Volume 5: Structural & Building Systems (`infraopt-structural`)")
st.caption("Veridia Regional Infrastructure Authority (VRIA) · All financial values in Dollar ($)")

solver_cfg = render_solver_config_sidebar("vol05")
recipes = [
    "5.1 2D Truss Maxwell Audit (Ch 1)",
    "5.1b Direct Stiffness & Deflections (Ch 1)",
    "5.2 Truss Sizing LP (Ch 2)",
    "5.2b Stress & Depth Sweeps (Ch 2)",
    "5.3 Steel Catalog MILP (Ch 3)",
    "5.3b Continuous vs Buckling & Grouping (Ch 3)",
    "5.4 RC Beam Sizing NLP (Ch 4)",
    "5.4b Cost-Carbon & SCM Concrete Sweep (Ch 4)",
    "5.5 Cost-Carbon Pareto NSGA-II (Ch 5)",
    "5.5b Structural Bay System Archetypes (Ch 5)",
    "5.6 Seismic Retrofit MILP (Ch 6)",
    "5.6b Budget Frontier vs Lowest-%NBS (Ch 6)",
    "5.7 1R1C Thermal Calibration (Ch 7)",
    "5.7b Holdout Validation & Thermal Mass (Ch 7)",
    "5.8 HVAC Pre-Cooling MPC (Ch 8)",
    "5.8b MPC vs Thermostat & Comfort Band (Ch 8)",
    "5.9 Heat Pump + Buffer Tank LP (Ch 9)",
    "5.9b Tank Size & Demand-Charge Sweeps (Ch 9)",
    "5.10 Envelope Retrofit MILP (Ch 10)",
    "5.10b Budget Frontier vs Greedy Payback (Ch 10)",
    "5.11 Stochastic Weather Dispatch LP (Ch 11)",
    "5.11b CVaR Weather Risk Frontier (Ch 11)",
    "5.12 Safe Building Shield QP (Ch 12)",
    "5.12b 24-Hour Safe RL HVAC Episode (Ch 12)",
]
choice = st.sidebar.selectbox("Select Recipe", recipes, key="vol05_recipe")

if choice == "5.1 2D Truss Maxwell Audit (Ch 1)":
    nodes_df, nb = load_or_upload_csv("v5_1_n", "vol05/veridia_truss_nodes.csv", "Truss Nodes CSV")
    mems_df, mb = load_or_upload_csv("v5_1_m", "vol05/veridia_truss_members.csv", "Truss Members CSV")
    if st.button("Run Optimization", type="primary", key="run_v5_1"):
        _, rep = audit_2d_truss(nodes_df, mems_df)
        st.session_state["res::v5_1"] = (rep, nb + mb)
    if "res::v5_1" in st.session_state:
        rep, inp = st.session_state["res::v5_1"]
        render_solver_status_banner("ok" if rep.passed else "failed", label="Stability Audit")
        render_scenario_comparison("v5_1", {"Maxwell Index": float(rep.maxwell_index), "Members": float(rep.member_count), "Reactions": float(rep.reaction_count), "Net Fy (kN)": rep.net_fy_kn})
        detail_df = pd.DataFrame([{"stability_class": rep.stability_class, "passed": rep.passed, "issues": "; ".join(rep.issues) or "None"}])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("5.1", "Volume 5", inp, "networkx", "ok" if rep.passed else "issues", rep.passed, {"maxwell_index": rep.maxwell_index}, detail_df)

elif choice == "5.1b Direct Stiffness & Deflections (Ch 1)":
    nodes_df, nb = load_or_upload_csv("v5_1b_n", "vol05/veridia_truss_nodes.csv", "Truss Nodes CSV")
    mems_df, mb = load_or_upload_csv("v5_1b_m", "vol05/veridia_truss_members.csv", "Truss Members CSV")
    if st.button("Run Optimization", type="primary", key="run_v5_1b"):
        ana = compute_truss_stiffness_and_reactions(nodes_df, mems_df)
        st.session_state["res::v5_1b"] = (ana, nb + mb)
    if "res::v5_1b" in st.session_state:
        ana, inp = st.session_state["res::v5_1b"]
        render_solver_status_banner(ana.status)
        render_scenario_comparison("v5_1b", {"Max Deflection (mm)": ana.max_deflection_mm, "Max Tension (kN)": ana.max_tension_kn, "Max Compression (kN)": ana.max_compression_kn})
        mdf = pd.DataFrame([m.model_dump() for m in ana.members])
        st.plotly_chart(px.bar(mdf, x="member_id", y="axial_force_kn", color="force_type", title="Member Axial Forces (kN, +Tension / -Compression)"), use_container_width=True)
        render_export_bar("5.1b", "Volume 5", inp, "numpy-dsm", ana.status, True, {"max_deflection_mm": ana.max_deflection_mm}, mdf)

elif choice == "5.2 Truss Sizing LP (Ch 2)":
    nodes_df, nb = load_or_upload_csv("v5_2_n", "vol05/veridia_truss_nodes.csv", "Truss Nodes CSV")
    mems_df, mb = load_or_upload_csv("v5_2_m", "vol05/veridia_truss_members.csv", "Truss Members CSV")
    stress = st.sidebar.slider("Allowable Stress (MPa)", 150.0, 350.0, 250.0, 10.0)
    if st.button("Run Optimization", type="primary", key="run_v5_2"):
        res = solve_truss_sizing_lp(nodes_df, mems_df, allowable_stress_mpa=stress)
        st.session_state["res::v5_2"] = (res, nb + mb)
    if "res::v5_2" in st.session_state:
        res, inp = st.session_state["res::v5_2"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v5_2", {"Total Mass (kg)": res.total_mass_kg, "Carbon (kgCO2e)": res.total_embodied_carbon_kgco2e})
        detail_df = pd.DataFrame([{"member_id": k, "area_mm2": v, "force_kn": res.member_forces_kn[k], "util_pct": res.member_utilization_pct[k]} for k, v in res.member_areas_mm2.items()])
        st.plotly_chart(px.bar(detail_df, x="member_id", y="area_mm2", title="Optimal Continuous Member Areas (mm2)"), use_container_width=True)
        render_export_bar("5.2", "Volume 5", inp, "scipy-highs", res.status, res.status == "optimal", {"total_mass_kg": res.total_mass_kg}, detail_df)

elif choice == "5.2b Stress & Depth Sweeps (Ch 2)":
    nodes_df, nb = load_or_upload_csv("v5_2b_n", "vol05/veridia_truss_nodes.csv", "Truss Nodes CSV")
    mems_df, mb = load_or_upload_csv("v5_2b_m", "vol05/veridia_truss_members.csv", "Truss Members CSV")
    if st.button("Run Optimization", type="primary", key="run_v5_2b"):
        rep = sweep_truss_stress_and_depth(nodes_df, mems_df)
        st.session_state["res::v5_2b"] = (rep, nb + mb)
    if "res::v5_2b" in st.session_state:
        rep, inp = st.session_state["res::v5_2b"]
        render_solver_status_banner("optimal")
        sdf = pd.DataFrame([x.model_dump() for x in rep.stress_sweep])
        ddf = pd.DataFrame([x.model_dump() for x in rep.depth_sweep])
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.line(sdf, x="allowable_stress_mpa", y="total_mass_kg", markers=True, title="Mass vs. Allowable Stress (MPa)"), use_container_width=True)
        c2.plotly_chart(px.line(ddf, x="depth_m", y="total_mass_kg", markers=True, title=f"Mass vs. Truss Depth (Opt = {rep.optimal_depth_m} m)"), use_container_width=True)
        render_export_bar("5.2b", "Volume 5", inp, "scipy-highs", "optimal", True, {"optimal_depth_m": rep.optimal_depth_m}, ddf)

elif choice == "5.3 Steel Catalog MILP (Ch 3)":
    nodes_df, nb = load_or_upload_csv("v5_3_n", "vol05/veridia_truss_nodes.csv", "Truss Nodes CSV")
    mems_df, mb = load_or_upload_csv("v5_3_m", "vol05/veridia_truss_members.csv", "Truss Members CSV")
    cat_df, cb = load_or_upload_csv("v5_3_c", "vol05/veridia_steel_catalog.csv", "Steel Catalog CSV")
    if st.button("Run Optimization", type="primary", key="run_v5_3"):
        res = solve_steel_catalog_milp(nodes_df, mems_df, cat_df, solver_cfg=solver_cfg)
        st.session_state["res::v5_3"] = (res, nb + mb + cb)
    if "res::v5_3" in st.session_state:
        res, inp = st.session_state["res::v5_3"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v5_3", {"Total Mass (kg)": res.total_mass_kg, "Steel Cost ($)": res.total_cost_dollar, "Carbon (kgCO2e)": res.total_embodied_carbon_kgco2e})
        detail_df = pd.DataFrame([p.model_dump() for p in res.plans])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("5.3", "Volume 5", inp, solver_cfg.backend, res.status, res.status.lower() in {"optimal", "feasible"}, {"total_mass_kg": res.total_mass_kg}, detail_df)

elif choice == "5.3b Continuous vs Buckling & Grouping (Ch 3)":
    nodes_df, nb = load_or_upload_csv("v5_3b_n", "vol05/veridia_truss_nodes.csv", "Truss Nodes CSV")
    mems_df, mb = load_or_upload_csv("v5_3b_m", "vol05/veridia_truss_members.csv", "Truss Members CSV")
    cat_df, cb = load_or_upload_csv("v5_3b_c", "vol05/veridia_steel_catalog.csv", "Steel Catalog CSV")
    if st.button("Run Optimization", type="primary", key="run_v5_3b"):
        cmp = compare_continuous_vs_discrete_steel(nodes_df, mems_df, cat_df, solver_cfg=solver_cfg)
        st.session_state["res::v5_3b"] = (cmp, nb + mb + cb)
    if "res::v5_3b" in st.session_state:
        cmp, inp = st.session_state["res::v5_3b"]
        render_solver_status_banner("optimal")
        cdf = pd.DataFrame([
            {"model": "Continuous LP", "mass_kg": cmp.continuous_lp_mass_kg},
            {"model": "Discrete Yield-Only", "mass_kg": cmp.discrete_yield_only.total_mass_kg},
            {"model": "Discrete + Buckling", "mass_kg": cmp.discrete_buckling.total_mass_kg},
            {"model": "Grouped (Fabrication)", "mass_kg": cmp.discrete_grouped.total_mass_kg},
        ])
        st.plotly_chart(px.bar(cdf, x="model", y="mass_kg", title="Truss Mass Penalty: Discretization, Buckling & Grouping"), use_container_width=True)
        render_export_bar("5.3b", "Volume 5", inp, solver_cfg.backend, "optimal", True, {"buckling_penalty_pct": cmp.buckling_penalty_pct}, cdf)

elif choice == "5.4 RC Beam Sizing NLP (Ch 4)":
    moment = st.sidebar.slider("Factored Moment (kNm)", 100.0, 500.0, 280.0, 20.0)
    cw = st.sidebar.slider("Carbon Weight", 0.0, 1.0, 0.3, 0.1)
    if st.button("Run Optimization", type="primary", key="run_v5_4"):
        res = solve_rc_beam_sizing(factored_moment_knm=moment, carbon_weight=cw)
        st.session_state["res::v5_4"] = (res, json.dumps({"moment": moment, "cw": cw}).encode("utf-8"))
    if "res::v5_4" in st.session_state:
        res, inp = st.session_state["res::v5_4"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v5_4", {"Total Depth (mm)": res.total_depth_mm, "Cost ($/m)": res.cost_dollar_per_m, "Carbon (kgCO2e/m)": res.carbon_kgco2e_per_m})
        detail_df = pd.DataFrame([res.model_dump()])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("5.4", "Volume 5", inp, "scipy-SLSQP", res.status, res.status == "optimal", {"cost_dollar_per_m": res.cost_dollar_per_m}, detail_df)

elif choice == "5.4b Cost-Carbon & SCM Concrete Sweep (Ch 4)":
    moment = st.sidebar.slider("Factored Moment (kNm)", 100.0, 500.0, 280.0, 20.0)
    if st.button("Run Optimization", type="primary", key="run_v5_4b"):
        rep = sweep_rc_beam_cost_carbon(factored_moment_knm=moment)
        st.session_state["res::v5_4b"] = (rep, f"m:{moment}".encode())
    if "res::v5_4b" in st.session_state:
        rep, inp = st.session_state["res::v5_4b"]
        render_solver_status_banner("optimal")
        wdf = pd.DataFrame([x.model_dump() for x in rep.weight_sweep])
        sdf = pd.DataFrame([x.model_dump() for x in rep.scm_comparison])
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.line(wdf, x="cost_dollar_per_m", y="carbon_kgco2e_per_m", markers=True, title="RC Beam Cost vs. Embodied Carbon"), use_container_width=True)
        c2.plotly_chart(px.bar(sdf, x="scm_label", y="carbon_kgco2e_per_m", title="SCM Concrete Carbon Comparison (kgCO2e/m)"), use_container_width=True)
        render_export_bar("5.4b", "Volume 5", inp, "scipy-SLSQP", "optimal", True, {"points": len(wdf)}, sdf)

elif choice == "5.5 Cost-Carbon Pareto NSGA-II (Ch 5)":
    pop = st.sidebar.slider("Population Size", 30, 100, 60, 10)
    gens = st.sidebar.slider("Generations", 15, 60, 35, 5)
    if st.button("Run Optimization", type="primary", key="run_v5_5"):
        res = solve_structural_cost_carbon_pareto(pop_size=pop, n_gen=gens, seed=42)
        st.session_state["res::v5_5"] = (res, f"{pop}:{gens}".encode())
    if "res::v5_5" in st.session_state:
        res, inp = st.session_state["res::v5_5"]
        render_solver_status_banner(res.status)
        detail_df = pd.DataFrame({"cost_dollar_m2": res.costs_dollar_m2, "carbon_kgco2e_m2": res.carbon_kgco2e_m2, "span_m": res.spans_m, "depth_mm": res.depths_mm})
        st.plotly_chart(px.scatter(detail_df, x="cost_dollar_m2", y="carbon_kgco2e_m2", hover_data=["span_m", "depth_mm"], title="Floor Grid Cost ($/m2) vs. Carbon Pareto"), use_container_width=True)
        render_export_bar("5.5", "Volume 5", inp, "pymoo-NSGA2", res.status, res.pareto_count > 0, {"knee_cost_dollar_m2": res.knee_cost_dollar_m2}, detail_df)

elif choice == "5.5b Structural Bay System Archetypes (Ch 5)":
    if st.button("Run Optimization", type="primary", key="run_v5_5b"):
        rep = compare_structural_grid_systems(pop_size=50, n_gen=30, seed=42)
        st.session_state["res::v5_5b"] = (rep, b"archetypes")
    if "res::v5_5b" in st.session_state:
        rep, inp = st.session_state["res::v5_5b"]
        render_solver_status_banner(rep.pareto.status)
        adf = pd.DataFrame([x.model_dump() for x in rep.archetypes])
        st.plotly_chart(px.scatter(adf, x="cost_dollar_m2", y="carbon_kgco2e_m2", color="system_name", size="structural_depth_mm", title="RC vs. Steel-Composite vs. Mass-Timber Archetypes"), use_container_width=True)
        render_export_bar("5.5b", "Volume 5", inp, "pymoo-NSGA2", rep.pareto.status, True, {"archetypes": len(adf)}, adf)

elif choice == "5.6 Seismic Retrofit MILP (Ch 6)":
    b_df, bb = load_or_upload_csv("v5_6_b", "vol05/veridia_seismic_buildings.csv", "Seismic Buildings CSV")
    budget = st.sidebar.slider("Annual Budget ($)", 1_000_000.0, 2_500_000.0, 1_500_000.0, 100_000.0)
    if st.button("Run Optimization", type="primary", key="run_v5_6"):
        res = solve_seismic_retrofit_portfolio(b_df, annual_budget_dollar=budget, horizon_years=10, solver_cfg=solver_cfg)
        st.session_state["res::v5_6"] = (res, bb)
    if "res::v5_6" in st.session_state:
        res, inp = st.session_state["res::v5_6"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v5_6", {"Total Spend ($)": res.total_spend_dollar, "Risk Reduction (%)": res.risk_reduction_pct})
        detail_df = pd.DataFrame([s.model_dump() for s in res.schedule]) if res.schedule else pd.DataFrame([{"note": "none"}])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("5.6", "Volume 5", inp, solver_cfg.backend, res.status, res.status.lower() in {"optimal", "feasible"}, {"risk_reduction_pct": res.risk_reduction_pct}, detail_df)

elif choice == "5.6b Budget Frontier vs Lowest-%NBS (Ch 6)":
    b_df, bb = load_or_upload_csv("v5_6b_b", "vol05/veridia_seismic_buildings.csv", "Seismic Buildings CSV")
    if st.button("Run Optimization", type="primary", key="run_v5_6b"):
        pts = sweep_seismic_budget_frontier(b_df, solver_cfg=solver_cfg)
        st.session_state["res::v5_6b"] = (pts, bb)
    if "res::v5_6b" in st.session_state:
        pts, inp = st.session_state["res::v5_6b"]
        render_solver_status_banner("optimal")
        fdf = pd.DataFrame([x.model_dump() for x in pts])
        st.plotly_chart(px.line(fdf, x="annual_budget_dollar", y=["risk_reduction_pct", "greedy_risk_reduction_pct"], markers=True, title="Seismic Risk Reduction (%): MILP vs. Lowest-%NBS Greedy"), use_container_width=True)
        render_export_bar("5.6b", "Volume 5", inp, solver_cfg.backend, "optimal", True, {"points": len(fdf)}, fdf)

elif choice == "5.7 1R1C Thermal Calibration (Ch 7)":
    rc_df, rb = load_or_upload_csv("v5_7_r", "vol05/veridia_rc_telemetry_24h.csv", "RC Telemetry CSV")
    if st.button("Run Optimization", type="primary", key="run_v5_7"):
        res = calibrate_1r1c_zone(rc_df["t_measured_c"].tolist(), rc_df["t_out_c"].tolist(), rc_df["q_sol_kw"].tolist(), rc_df["q_int_kw"].tolist(), rc_df["q_hvac_kw"].tolist())
        st.session_state["res::v5_7"] = (res, rb)
    if "res::v5_7" in st.session_state:
        res, inp = st.session_state["res::v5_7"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v5_7", {"R_eff (C/kW)": res.r_eff_c_per_kw, "C_eff (kWh/C)": res.c_eff_kwh_per_c, "Tau (h)": res.tau_hours, "RMSE (C)": res.train_rmse_c})
        detail_df = pd.DataFrame({"hour": rc_df["hour"], "measured_c": rc_df["t_measured_c"], "predicted_c": res.predicted_temp_c})
        st.plotly_chart(px.line(detail_df.melt(id_vars="hour"), x="hour", y="value", color="variable", title="1R1C Zone Calibration Fit (°C)"), use_container_width=True)
        render_export_bar("5.7", "Volume 5", inp, "scipy-trf", res.status, True, {"train_rmse_c": res.train_rmse_c}, detail_df)

elif choice == "5.7b Holdout Validation & Thermal Mass (Ch 7)":
    rc_df, rb = load_or_upload_csv("v5_7b_r", "vol05/veridia_rc_telemetry_24h.csv", "RC Telemetry CSV")
    if st.button("Run Optimization", type="primary", key="run_v5_7b"):
        rep = validate_1r1c_and_precool_sensitivity(rc_df["t_measured_c"].tolist(), rc_df["t_out_c"].tolist(), rc_df["q_sol_kw"].tolist(), rc_df["q_int_kw"].tolist(), rc_df["q_hvac_kw"].tolist())
        st.session_state["res::v5_7b"] = (rep, rb)
    if "res::v5_7b" in st.session_state:
        rep, inp = st.session_state["res::v5_7b"]
        render_solver_status_banner(rep.full_fit.status)
        render_scenario_comparison("v5_7b", {"Train RMSE (C)": rep.holdout_train_rmse_c, "Test RMSE (C)": rep.holdout_test_rmse_c})
        mdf = pd.DataFrame({"hour": list(range(len(rep.mass_curves[0].temp_coastdown_c))), **{c.label: c.temp_coastdown_c for c in rep.mass_curves}})
        st.plotly_chart(px.line(mdf.melt(id_vars="hour"), x="hour", y="value", color="variable", title="Uncooled Coast-Down by Thermal Mass (°C)"), use_container_width=True)
        render_export_bar("5.7b", "Volume 5", inp, "scipy-trf", "ok", True, {"holdout_test_rmse_c": rep.holdout_test_rmse_c}, mdf)

elif choice == "5.8 HVAC Pre-Cooling MPC (Ch 8)":
    df, db = load_or_upload_csv("v5_8_h", "vol05/veridia_hvac_mpc_24h.csv", "HVAC 24h CSV")
    horizon = st.sidebar.slider("MPC Horizon (h)", 4, 24, 12, 1)
    if st.button("Run Optimization", type="primary", key="run_v5_8"):
        res = simulate_hvac_mpc(21.0, df["t_out_c"].tolist(), df["q_sol_kw"].tolist(), df["q_int_kw"].tolist(), df["tariff_dollar_kwh"].tolist(), df["t_min_c"].tolist(), df["t_max_c"].tolist(), horizon=horizon, r_eff_c_per_kw=1.35, c_eff_kwh_per_c=42.0, solar_factor=0.28)
        st.session_state["res::v5_8"] = (res, db)
    if "res::v5_8" in st.session_state:
        res, inp = st.session_state["res::v5_8"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v5_8", {"Energy Cost ($)": res.total_energy_cost_dollar, "Cooling (kWh)": res.total_cooling_kwh, "Max Viol. (C)": res.max_comfort_violation_c})
        detail_df = pd.DataFrame({"hour": df["hour"], "zone_temp_c": res.zone_temp_c[:-1], "cooling_kw": res.cooling_elec_kw})
        st.plotly_chart(px.line(detail_df, x="hour", y="zone_temp_c", markers=True, title="Zone Temperature Trajectory (°C)"), use_container_width=True)
        render_export_bar("5.8", "Volume 5", inp, "scipy-highs", res.status, True, {"energy_cost_dollar": res.total_energy_cost_dollar}, detail_df)

elif choice == "5.8b MPC vs Thermostat & Comfort Band (Ch 8)":
    df, db = load_or_upload_csv("v5_8b_h", "vol05/veridia_hvac_mpc_24h.csv", "HVAC 24h CSV")
    if st.button("Run Optimization", type="primary", key="run_v5_8b"):
        cmp = compare_hvac_mpc_vs_thermostat(21.0, df["t_out_c"].tolist(), df["q_sol_kw"].tolist(), df["q_int_kw"].tolist(), df["tariff_dollar_kwh"].tolist(), df["t_min_c"].tolist(), df["t_max_c"].tolist(), df["noisy_t_out_c"].tolist(), df["noisy_q_sol_kw"].tolist())
        st.session_state["res::v5_8b"] = (cmp, db)
    if "res::v5_8b" in st.session_state:
        cmp, inp = st.session_state["res::v5_8b"]
        render_solver_status_banner(cmp.mpc_perfect.status)
        render_scenario_comparison("v5_8b", {"Thermostat ($)": cmp.thermostat_cost_dollar, "MPC Perfect ($)": cmp.mpc_perfect.total_energy_cost_dollar, "Savings (%)": cmp.savings_pct})
        bdf = pd.DataFrame([x.model_dump() for x in cmp.band_sweep])
        st.plotly_chart(px.line(bdf, x="band_half_width_c", y="total_energy_cost_dollar", markers=True, title="Daily Cooling Cost vs. Comfort-Band Half-Width (±°C)"), use_container_width=True)
        render_export_bar("5.8b", "Volume 5", inp, "scipy-highs", "optimal", True, {"savings_pct": cmp.savings_pct}, bdf)

elif choice == "5.9 Heat Pump + Buffer Tank LP (Ch 9)":
    df, db = load_or_upload_csv("v5_9_h", "vol05/veridia_hp_buffer_24h.csv", "Heat Pump 24h CSV")
    if st.button("Run Optimization", type="primary", key="run_v5_9"):
        res = solve_heat_pump_storage(df["thermal_load_kw"].tolist(), df["base_elec_load_kw"].tolist(), df["tariff_dollar_kwh"].tolist(), df["cop"].tolist(), solver_cfg=solver_cfg)
        st.session_state["res::v5_9"] = (res, db)
    if "res::v5_9" in st.session_state:
        res, inp = st.session_state["res::v5_9"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v5_9", {"Total Cost ($)": res.total_cost_dollar, "Savings ($/day)": res.net_savings_dollar, "Peak Site (kW)": res.peak_site_kw})
        detail_df = pd.DataFrame({"hour": df["hour"], "hp_elec_kw": res.hp_elec_kw, "tank_kwh_th": res.tank_energy_kwh_th[:-1]})
        st.plotly_chart(px.bar(detail_df, x="hour", y="hp_elec_kw", title="Heat Pump Electrical Dispatch (kW)"), use_container_width=True)
        render_export_bar("5.9", "Volume 5", inp, solver_cfg.backend, res.status, res.status == "optimal", {"net_savings_dollar": res.net_savings_dollar}, detail_df)

elif choice == "5.9b Tank Size & Demand-Charge Sweeps (Ch 9)":
    df, db = load_or_upload_csv("v5_9b_h", "vol05/veridia_hp_buffer_24h.csv", "Heat Pump 24h CSV")
    if st.button("Run Optimization", type="primary", key="run_v5_9b"):
        rep = sweep_heat_pump_tank_and_demand_charge(df["thermal_load_kw"].tolist(), df["base_elec_load_kw"].tolist(), df["tariff_dollar_kwh"].tolist(), df["cop"].tolist(), solver_cfg=solver_cfg)
        st.session_state["res::v5_9b"] = (rep, db)
    if "res::v5_9b" in st.session_state:
        rep, inp = st.session_state["res::v5_9b"]
        render_solver_status_banner("optimal")
        tdf = pd.DataFrame([x.model_dump() for x in rep.tank_sweep])
        ddf = pd.DataFrame([x.model_dump() for x in rep.demand_sweep])
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.line(tdf, x="tank_max_kwh_th", y="net_savings_dollar", markers=True, title="Savings vs. Buffer Tank Size (kWh_th)"), use_container_width=True)
        c2.plotly_chart(px.line(ddf, x="demand_charge_dollar_kw_day", y="peak_site_kw", markers=True, title="Peak Site kW vs. Demand Charge"), use_container_width=True)
        render_export_bar("5.9b", "Volume 5", inp, solver_cfg.backend, "optimal", True, {"baseline_cost_dollar": rep.baseline_cost_dollar}, tdf)

elif choice == "5.10 Envelope Retrofit MILP (Ch 10)":
    em_df, eb = load_or_upload_csv("v5_10_e", "vol05/veridia_envelope_measures.csv", "Envelope Measures CSV")
    budget = st.sidebar.slider("Capital Budget ($)", 200_000.0, 1_300_000.0, 600_000.0, 50_000.0)
    if st.button("Run Optimization", type="primary", key="run_v5_10"):
        res = solve_envelope_retrofit_portfolio(em_df, capital_budget_dollar=budget, solver_cfg=solver_cfg)
        st.session_state["res::v5_10"] = (res, eb)
    if "res::v5_10" in st.session_state:
        res, inp = st.session_state["res::v5_10"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v5_10", {"CapEx ($)": res.total_capex_dollar, "Annual Savings ($)": res.total_annual_savings_dollar, "CO2 Saved (t/yr)": res.total_annual_co2_t_saved, "Payback (yr)": res.simple_payback_yr})
        detail_df = pd.DataFrame([m.model_dump() for m in res.selected_measures]) if res.selected_measures else pd.DataFrame([{"note": "none"}])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("5.10", "Volume 5", inp, solver_cfg.backend, res.status, res.status == "optimal", {"payback_yr": res.simple_payback_yr}, detail_df)

elif choice == "5.10b Budget Frontier vs Greedy Payback (Ch 10)":
    em_df, eb = load_or_upload_csv("v5_10b_e", "vol05/veridia_envelope_measures.csv", "Envelope Measures CSV")
    if st.button("Run Optimization", type="primary", key="run_v5_10b"):
        pts = sweep_envelope_budget_and_carbon_pareto(em_df, solver_cfg=solver_cfg)
        st.session_state["res::v5_10b"] = (pts, eb)
    if "res::v5_10b" in st.session_state:
        pts, inp = st.session_state["res::v5_10b"]
        render_solver_status_banner("optimal")
        fdf = pd.DataFrame([x.model_dump() for x in pts])
        st.plotly_chart(px.line(fdf, x="capital_budget_dollar", y=["total_annual_savings_dollar", "greedy_annual_savings_dollar"], markers=True, title="Annual Savings ($): MILP vs. Shortest-Payback Greedy"), use_container_width=True)
        render_export_bar("5.10b", "Volume 5", inp, solver_cfg.backend, "optimal", True, {"points": len(fdf)}, fdf)

elif choice == "5.11 Stochastic Weather Dispatch LP (Ch 11)":
    wx_df, wb = load_or_upload_csv("v5_11_w", "vol05/veridia_weather_scenarios.csv", "Weather Scenarios CSV")
    if st.button("Run Optimization", type="primary", key="run_v5_11"):
        res = solve_stochastic_building_dispatch(wx_df, solver_cfg=solver_cfg)
        st.session_state["res::v5_11"] = (res, wb)
    if "res::v5_11" in st.session_state:
        res, inp = st.session_state["res::v5_11"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v5_11", {"Precharge (kWh_th)": res.committed_precharge_kwh_th, "VSS Savings ($)": res.vss_savings_dollar, "EVPI ($)": res.evpi_dollar})
        odf = pd.DataFrame([x.model_dump() for x in res.scenario_outcomes])
        st.plotly_chart(px.bar(odf, x="scenario_id", y=["peak_topup_kwh_th", "discomfort_kwh_th"], barmode="group", title="Top-Up & Discomfort by Weather Scenario (kWh_th)"), use_container_width=True)
        render_export_bar("5.11", "Volume 5", inp, solver_cfg.backend, res.status, res.status == "optimal", {"vss_savings_dollar": res.vss_savings_dollar}, odf)

elif choice == "5.11b CVaR Weather Risk Frontier (Ch 11)":
    wx_df, wb = load_or_upload_csv("v5_11b_w", "vol05/veridia_weather_scenarios.csv", "Weather Scenarios CSV")
    if st.button("Run Optimization", type="primary", key="run_v5_11b"):
        fr = sweep_weather_risk_frontier(wx_df, solver_cfg=solver_cfg)
        mid = solve_cvar_building_dispatch(wx_df, risk_weight=0.5, solver_cfg=solver_cfg)
        st.session_state["res::v5_11b"] = (fr, mid, wb)
    if "res::v5_11b" in st.session_state:
        fr, mid, inp = st.session_state["res::v5_11b"]
        render_solver_status_banner(mid.status)
        render_scenario_comparison("v5_11b", {"Expected ($)": mid.expected_cost_dollar, "CVaR_80 ($)": mid.cvar_cost_dollar})
        fdf = pd.DataFrame([x.model_dump() for x in fr])
        st.plotly_chart(px.line(fdf, x="cvar_cost_dollar", y="expected_cost_dollar", markers=True, text="risk_weight", title="Expected Cost vs. Cold-Snap Tail Risk (CVaR_80)"), use_container_width=True)
        render_export_bar("5.11b", "Volume 5", inp, solver_cfg.backend, mid.status, True, {"cvar_cost_dollar": mid.cvar_cost_dollar}, fdf)

elif choice == "5.12 Safe Building Shield QP (Ch 12)":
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

elif choice == "5.12b 24-Hour Safe RL HVAC Episode (Ch 12)":
    df, db = load_or_upload_csv("v5_12b_r", "vol05/veridia_rl_hvac_episode_24h.csv", "24h RL HVAC CSV")
    if st.button("Run Optimization", type="primary", key="run_v5_12b"):
        ep = simulate_building_shield_episode(
            df["raw_hvac1_kw"].tolist(), df["raw_hvac2_kw"].tolist(),
            df["base_load_kw"].tolist(), df["t_out_c"].tolist(),
            df["q_sol_kw"].tolist(), df["q_int_kw"].tolist(),
            df["tariff_dollar_kwh"].tolist(), switchboard_limit_kw=260.0,
        )
        st.session_state["res::v5_12b"] = (ep, db)
    if "res::v5_12b" in st.session_state:
        ep, inp = st.session_state["res::v5_12b"]
        render_solver_status_banner(ep.status)
        render_scenario_comparison("v5_12b", {"Interventions (h)": float(ep.interventions_count), "Breaker Violations Prevented": float(ep.breaker_violations_prevented), "Max Safe Site (kW)": ep.max_safe_site_kw})
        sdf = pd.DataFrame([s.model_dump() for s in ep.steps])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sdf["hour"], y=sdf["total_site_raw_kw"], name="Raw RL Site (kW)", line=dict(dash="dash", color="#DC2626")))
        fig.add_trace(go.Scatter(x=sdf["hour"], y=sdf["total_site_safe_kw"], name="Shielded Safe Site (kW)", line=dict(width=3, color="#059669")))
        fig.add_hline(y=ep.switchboard_limit_kw, line_dash="dot", line_color="#1B365D", annotation_text="260 kW Breaker")
        fig.update_layout(title="24-Hour Raw RL vs. QP-Shielded Total Building Load (kW)")
        st.plotly_chart(fig, use_container_width=True)
        render_export_bar("5.12b", "Volume 5", inp, "scipy-SLSQP", ep.status, True, {"breaker_violations_prevented": ep.breaker_violations_prevented}, sdf, safety_shield_intervened=ep.interventions_count > 0)
