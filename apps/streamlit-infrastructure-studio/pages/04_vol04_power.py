"""Volume 4: Power & Renewable Energy Optimization Studio (24 Recipes)."""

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
from infraopt.power import (  # noqa: E402
    analyze_congestion_and_n1_dc_opf,
    audit_power_grid,
    compare_microgrid_mpc_vs_rule_based,
    compare_uc_relaxation_and_reserves,
    compare_unmanaged_vs_smart_ev_charging,
    compute_per_unit_network_profile,
    project_safe_grid_dispatch,
    simulate_grid_shield_episode,
    simulate_microgrid_mpc,
    solve_bess_arbitrage,
    solve_cvar_stochastic_dispatch,
    solve_dc_opf,
    solve_economic_dispatch,
    solve_grid_asset_renewal,
    solve_piecewise_economic_dispatch,
    solve_renewable_capacity_expansion,
    solve_smart_ev_charging,
    solve_stochastic_renewable_dispatch,
    solve_transmission_expansion,
    solve_unit_commitment,
    sweep_bess_degradation_and_size,
    sweep_decarbonization_frontier,
    sweep_dispatch_risk_frontier,
    sweep_grid_renewal_budget_frontier,
    sweep_merit_order_curve,
    sweep_tep_budget_and_congestion,
)

st.set_page_config(page_title="Vol 4 · Power", layout="wide")
st.title("Volume 4: Power & Renewable Energy (`infraopt-power`)")
st.caption("Veridia Regional Infrastructure Authority (VRIA) · All financial values in Dollar ($)")

solver_cfg = render_solver_config_sidebar("vol04")
recipes = [
    "4.1 Grid Topology Audit (Ch 1)",
    "4.1b Per-Unit & DC Loading Profile (Ch 1)",
    "4.2 Economic Dispatch LP (Ch 2)",
    "4.2b Piecewise ED & Merit-Order Sweep (Ch 2)",
    "4.3 DC-OPF & Nodal LMPs (Ch 3)",
    "4.3b Congestion & N-1 Outage Screen (Ch 3)",
    "4.4 Unit Commitment MILP (Ch 4)",
    "4.4b UC Relaxation, Hydro & Reserve Sweep (Ch 4)",
    "4.5 BESS Arbitrage & Peak Shaving (Ch 5)",
    "4.5b Degradation & Capacity Sweeps (Ch 5)",
    "4.6 Smart EV Depot Charging LP (Ch 6)",
    "4.6b Unmanaged vs Smart & Tx Sweep (Ch 6)",
    "4.7 Solar + Storage Microgrid MPC (Ch 7)",
    "4.7b MPC vs Rule-Based & Reserve Curve (Ch 7)",
    "4.8 Renewable Capacity Expansion LP (Ch 8)",
    "4.8b Decarbonization & Abatement Frontier (Ch 8)",
    "4.9 Transmission Expansion TEP MILP (Ch 9)",
    "4.9b TEP Budget Frontier & LMP Convergence (Ch 9)",
    "4.10 Grid Asset Renewal MILP (Ch 10)",
    "4.10b Budget Frontier vs Greedy (Ch 10)",
    "4.11 Stochastic Renewable Dispatch LP (Ch 11)",
    "4.11b CVaR Risk-Averse Dispatch Frontier (Ch 11)",
    "4.12 Safe Grid Dispatch Shield QP (Ch 12)",
    "4.12b 24-Hour Safe RL Inverter Episode (Ch 12)",
]
choice = st.sidebar.selectbox("Select Recipe", recipes, key="vol04_recipe")

if choice == "4.1 Grid Topology Audit (Ch 1)":
    buses_df, bb = load_or_upload_csv("v4_1_b", "vol04/veridia_power_buses.csv", "Buses CSV")
    lines_df, lb = load_or_upload_csv("v4_1_l", "vol04/veridia_power_lines.csv", "Lines CSV")
    gens_df, gb = load_or_upload_csv("v4_1_g", "vol04/veridia_power_generators.csv", "Generators CSV")
    if st.button("Run Optimization", type="primary", key="run_v4_1"):
        _, rep = audit_power_grid(buses_df, lines_df, gens_df)
        st.session_state["res::v4_1"] = (rep, bb + lb + gb)
    if "res::v4_1" in st.session_state:
        rep, inp = st.session_state["res::v4_1"]
        render_solver_status_banner("ok" if rep.passed else "failed", label="Audit Status")
        render_scenario_comparison(
            "v4_1",
            {
                "Total Load (MW)": rep.total_load_mw,
                "Gen Max (MW)": rep.total_gen_max_mw,
                "Reserve Margin (%)": rep.reserve_margin_pct,
                "In-Service Lines": float(rep.in_service_lines),
            },
        )
        detail_df = (
            pd.DataFrame([{"issue": i} for i in rep.issues])
            if rep.issues
            else pd.DataFrame([{"issue": "None — grid passed all pre-solve checks"}])
        )
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar(
            "4.1", "Volume 4", inp, "networkx", "ok" if rep.passed else "issues",
            rep.passed, {"reserve_margin_pct": rep.reserve_margin_pct}, detail_df,
        )

elif choice == "4.1b Per-Unit & DC Loading Profile (Ch 1)":
    buses_df, bb = load_or_upload_csv("v4_1b_b", "vol04/veridia_power_buses.csv", "Buses CSV")
    lines_df, lb = load_or_upload_csv("v4_1b_l", "vol04/veridia_power_lines.csv", "Lines CSV")
    gens_df, gb = load_or_upload_csv("v4_1b_g", "vol04/veridia_power_generators.csv", "Generators CSV")
    base_mva = st.sidebar.slider("System Base (MVA)", 50.0, 500.0, 100.0, 50.0)
    if st.button("Run Optimization", type="primary", key="run_v4_1b"):
        prof = compute_per_unit_network_profile(buses_df, lines_df, gens_df, base_mva=base_mva)
        st.session_state["res::v4_1b"] = (prof, bb + lb + gb)
    if "res::v4_1b" in st.session_state:
        prof, inp = st.session_state["res::v4_1b"]
        render_solver_status_banner("ok", label="Per-Unit Profile")
        render_scenario_comparison(
            "v4_1b",
            {
                "Z_base (Ohm)": prof.z_base_ohm,
                "Max Line Loading (%)": prof.max_loading_pct,
                "Angle Span (deg)": prof.total_abs_angle_span_deg,
            },
        )
        ldf = pd.DataFrame([x.model_dump() for x in prof.lines])
        st.plotly_chart(
            px.bar(ldf, x="line_id", y="loading_pct_est", color="overloaded_flag",
                   title="Estimated Pre-OPF DC Thermal Loading (%)"),
            use_container_width=True,
        )
        st.dataframe(ldf, use_container_width=True, hide_index=True)
        render_export_bar(
            "4.1b", "Volume 4", inp, "numpy-dc", "ok",
            len(prof.overloaded_lines) == 0, {"z_base_ohm": prof.z_base_ohm}, ldf,
        )

elif choice == "4.2 Economic Dispatch LP (Ch 2)":
    gens_df, gb = load_or_upload_csv("v4_2_g", "vol04/veridia_power_generators.csv", "Generators CSV")
    load_mw = st.sidebar.slider("Total Load (MW)", 150.0, 520.0, 420.0, 10.0)
    res_mw = st.sidebar.slider("Spinning Reserve (MW)", 0.0, 100.0, 35.0, 5.0)
    if st.button("Run Optimization", type="primary", key="run_v4_2"):
        res = solve_economic_dispatch(gens_df, load_mw, reserve_req_mw=res_mw, solver_cfg=solver_cfg)
        st.session_state["res::v4_2"] = (res, gb)
    if "res::v4_2" in st.session_state:
        res, inp = st.session_state["res::v4_2"]
        render_solver_status_banner(res.status)
        render_scenario_comparison(
            "v4_2",
            {
                "Total Cost ($/h)": res.total_cost_dollar_h,
                "SMP ($/MWh)": float(res.system_marginal_price_dollar_mwh or 0.0),
                "Emissions (tCO2/h)": res.total_emissions_tco2_h,
                "Reserve Headroom (MW)": res.headroom_reserve_mw,
            },
        )
        detail_df = pd.DataFrame([{"gen_id": k, "dispatch_mw": v} for k, v in res.dispatch_mw.items()])
        st.plotly_chart(px.bar(detail_df, x="gen_id", y="dispatch_mw", title="Merit-Order Generator Dispatch (MW)"), use_container_width=True)
        render_export_bar("4.2", "Volume 4", inp, solver_cfg.backend, res.status, res.status.lower() == "optimal", {"total_cost_dollar_h": res.total_cost_dollar_h}, detail_df)

elif choice == "4.2b Piecewise ED & Merit-Order Sweep (Ch 2)":
    gens_df, gb = load_or_upload_csv("v4_2b_g", "vol04/veridia_power_generators.csv", "Generators CSV")
    segs_df, sb = load_or_upload_csv("v4_2b_s", "vol04/veridia_ed_piecewise_segments.csv", "Segments CSV")
    load_mw = st.sidebar.slider("Total Load (MW)", 180.0, 520.0, 420.0, 10.0)
    if st.button("Run Optimization", type="primary", key="run_v4_2b"):
        pwl = solve_piecewise_economic_dispatch(segs_df, load_mw, reserve_req_mw=35.0, solver_cfg=solver_cfg)
        sweep = sweep_merit_order_curve(gens_df, [200, 260, 320, 360, 400, 440, 480, 510], solver_cfg=solver_cfg)
        st.session_state["res::v4_2b"] = (pwl, sweep, gb + sb)
    if "res::v4_2b" in st.session_state:
        pwl, sweep, inp = st.session_state["res::v4_2b"]
        render_solver_status_banner(pwl.status)
        render_scenario_comparison(
            "v4_2b",
            {
                "PWL Total Cost ($/h)": pwl.total_cost_dollar_h,
                "PWL SMP ($/MWh)": float(pwl.system_marginal_price_dollar_mwh or 0.0),
            },
        )
        sdf = pd.DataFrame([p.model_dump() for p in sweep])
        fig = px.line(sdf, x="load_mw", y="smp_dollar_mwh", markers=True, title="System Marginal Price Step Curve ($/MWh)")
        st.plotly_chart(fig, use_container_width=True)
        render_export_bar("4.2b", "Volume 4", inp, solver_cfg.backend, pwl.status, pwl.status.lower() == "optimal", {"pwl_cost_dollar_h": pwl.total_cost_dollar_h}, sdf)

elif choice == "4.3 DC-OPF & Nodal LMPs (Ch 3)":
    buses_df, bb = load_or_upload_csv("v4_3_b", "vol04/veridia_power_buses.csv", "Buses CSV")
    lines_df, lb = load_or_upload_csv("v4_3_l", "vol04/veridia_power_lines.csv", "Lines CSV")
    gens_df, gb = load_or_upload_csv("v4_3_g", "vol04/veridia_power_generators.csv", "Generators CSV")
    if st.button("Run Optimization", type="primary", key="run_v4_3"):
        res = solve_dc_opf(buses_df, lines_df, gens_df, solver_cfg=solver_cfg)
        st.session_state["res::v4_3"] = (res, bb + lb + gb)
    if "res::v4_3" in st.session_state:
        res, inp = st.session_state["res::v4_3"]
        render_solver_status_banner(res.status)
        render_scenario_comparison(
            "v4_3",
            {
                "Total Cost ($/h)": res.total_cost_dollar_h,
                "LMP Spread ($/MWh)": res.lmp_spread_dollar_mwh,
                "Congestion Rent ($/h)": res.congestion_rent_dollar_h,
                "Congested Lines": float(len(res.congested_lines)),
            },
        )
        detail_df = pd.DataFrame([{"bus_id": k, "lmp_dollar_mwh": v} for k, v in res.bus_lmps_dollar_mwh.items()])
        st.plotly_chart(px.bar(detail_df, x="bus_id", y="lmp_dollar_mwh", title="Nodal Locational Marginal Prices ($/MWh)"), use_container_width=True)
        render_export_bar("4.3", "Volume 4", inp, solver_cfg.backend, res.status, res.status.lower() == "optimal", {"total_cost_dollar_h": res.total_cost_dollar_h}, detail_df)

elif choice == "4.3b Congestion & N-1 Outage Screen (Ch 3)":
    buses_df, bb = load_or_upload_csv("v4_3b_b", "vol04/veridia_power_buses.csv", "Buses CSV")
    lines_df, lb = load_or_upload_csv("v4_3b_l", "vol04/veridia_power_lines.csv", "Lines CSV")
    gens_df, gb = load_or_upload_csv("v4_3b_g", "vol04/veridia_power_generators.csv", "Generators CSV")
    if st.button("Run Optimization", type="primary", key="run_v4_3b"):
        ana = analyze_congestion_and_n1_dc_opf(buses_df, lines_df, gens_df, solver_cfg=solver_cfg)
        st.session_state["res::v4_3b"] = (ana, bb + lb + gb)
    if "res::v4_3b" in st.session_state:
        ana, inp = st.session_state["res::v4_3b"]
        render_solver_status_banner(ana.base_result.status)
        render_scenario_comparison(
            "v4_3b",
            {
                "Unconstrained ED ($/h)": ana.unconstrained_ed_cost_dollar_h,
                "DC-OPF Cost ($/h)": ana.dc_opf_cost_dollar_h,
                "Re-Dispatch Cost ($/h)": ana.redispatch_cost_dollar_h,
            },
        )
        n1_df = pd.DataFrame([x.model_dump() for x in ana.n1_screen])
        sw_df = pd.DataFrame([x.model_dump() for x in ana.corridor_sweep])
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.bar(n1_df, x="outaged_line_id", y="load_shed_mw", title="N-1 Line Outage Load Shed (MW)"), use_container_width=True)
        c2.plotly_chart(px.line(sw_df, x="limit_mw", y="lmp_spread_dollar_mwh", markers=True, title=f"LMP Spread vs. {sw_df['line_id'].iloc[0]} Thermal Limit"), use_container_width=True)
        render_export_bar("4.3b", "Volume 4", inp, solver_cfg.backend, ana.base_result.status, True, {"redispatch_cost_dollar_h": ana.redispatch_cost_dollar_h}, n1_df)

elif choice == "4.4 Unit Commitment MILP (Ch 4)":
    gens_df, gb = load_or_upload_csv("v4_4_g", "vol04/veridia_power_generators.csv", "Generators CSV")
    prof_df, pb = load_or_upload_csv("v4_4_l", "vol04/veridia_load_24h.csv", "24h Load Profile CSV")
    res_mw = st.sidebar.slider("Spinning Reserve (MW)", 0.0, 80.0, 35.0, 5.0)
    if st.button("Run Optimization", type="primary", key="run_v4_4"):
        res = solve_unit_commitment(gens_df, prof_df["load_mw"].tolist(), reserve_req_mw=res_mw, solver_cfg=solver_cfg)
        st.session_state["res::v4_4"] = (res, gb + pb)
    if "res::v4_4" in st.session_state:
        res, inp = st.session_state["res::v4_4"]
        render_solver_status_banner(res.status)
        render_scenario_comparison(
            "v4_4",
            {
                "Total Cost ($)": res.total_cost_dollar,
                "Startup Cost ($)": res.total_startup_cost_dollar,
                "No-Load Cost ($)": res.total_no_load_cost_dollar,
                "Startups": float(res.total_startups),
            },
        )
        detail_df = pd.DataFrame({"hour": list(range(len(prof_df))), **res.dispatch_mw})
        st.plotly_chart(px.area(detail_df.melt(id_vars="hour"), x="hour", y="value", color="variable", title="24-Hour Unit Commitment Dispatch Stack (MW)"), use_container_width=True)
        render_export_bar("4.4", "Volume 4", inp, solver_cfg.backend, res.status, res.status.lower() in {"optimal", "feasible"}, {"total_cost_dollar": res.total_cost_dollar}, detail_df)

elif choice == "4.4b UC Relaxation, Hydro & Reserve Sweep (Ch 4)":
    gens_df, gb = load_or_upload_csv("v4_4b_g", "vol04/veridia_power_generators.csv", "Generators CSV")
    prof_df, pb = load_or_upload_csv("v4_4b_l", "vol04/veridia_load_24h.csv", "24h Load Profile CSV")
    if st.button("Run Optimization", type="primary", key="run_v4_4b"):
        cmp = compare_uc_relaxation_and_reserves(gens_df, prof_df["load_mw"].tolist(), reserve_req_mw=35.0, solver_cfg=solver_cfg)
        st.session_state["res::v4_4b"] = (cmp, gb + pb)
    if "res::v4_4b" in st.session_state:
        cmp, inp = st.session_state["res::v4_4b"]
        render_solver_status_banner(cmp.milp_full.status)
        render_scenario_comparison(
            "v4_4b",
            {
                "Full MILP Cost ($)": cmp.milp_full.total_cost_dollar,
                "LP Relaxation ($)": cmp.lp_relaxation_cost_dollar,
                "Integrality Gap ($)": cmp.integrality_gap_dollar,
                "Gap (%)": cmp.integrality_gap_pct,
            },
        )
        sdf = pd.DataFrame([x.model_dump() for x in cmp.reserve_sweep])
        st.plotly_chart(px.line(sdf, x="reserve_req_mw", y="total_cost_dollar", markers=True, title="24h UC Cost vs. Spinning Reserve Requirement ($)"), use_container_width=True)
        render_export_bar("4.4b", "Volume 4", inp, solver_cfg.backend, cmp.milp_full.status, True, {"integrality_gap_dollar": cmp.integrality_gap_dollar}, sdf)

elif choice == "4.5 BESS Arbitrage & Peak Shaving (Ch 5)":
    prof_df, pb = load_or_upload_csv("v4_5_l", "vol04/veridia_load_24h.csv", "24h Price & Site Load CSV")
    deg = st.sidebar.slider("Degradation Cost ($/MWh)", 0.0, 40.0, 8.0, 1.0)
    dc = st.sidebar.slider("Demand Charge ($/MW-day)", 0.0, 600.0, 250.0, 25.0)
    if st.button("Run Optimization", type="primary", key="run_v4_5"):
        res = solve_bess_arbitrage(
            prof_df["wholesale_price_dollar_mwh"].tolist(),
            prof_df["site_load_mw"].tolist(),
            deg_cost_dollar_mwh=deg,
            demand_charge_dollar_mw_day=dc,
            solver_cfg=solver_cfg,
        )
        st.session_state["res::v4_5"] = (res, pb)
    if "res::v4_5" in st.session_state:
        res, inp = st.session_state["res::v4_5"]
        render_solver_status_banner(res.status)
        render_scenario_comparison(
            "v4_5",
            {
                "Total Cost ($)": res.total_cost_dollar,
                "Net Savings ($/day)": res.net_savings_dollar,
                "Peak Import (MW)": res.peak_import_mw,
                "Equiv. Cycles": res.equivalent_cycles,
            },
        )
        detail_df = pd.DataFrame({
            "hour": list(range(len(res.charge_mw))),
            "charge_mw": res.charge_mw,
            "discharge_mw": res.discharge_mw,
            "soc_mwh": res.soc_mwh[:-1],
        })
        st.plotly_chart(px.line(detail_df, x="hour", y="soc_mwh", markers=True, title="BESS State of Charge (MWh)"), use_container_width=True)
        render_export_bar("4.5", "Volume 4", inp, solver_cfg.backend, res.status, res.status.lower() == "optimal", {"net_savings_dollar": res.net_savings_dollar}, detail_df)

elif choice == "4.5b Degradation & Capacity Sweeps (Ch 5)":
    prof_df, pb = load_or_upload_csv("v4_5b_l", "vol04/veridia_load_24h.csv", "24h Price & Site Load CSV")
    if st.button("Run Optimization", type="primary", key="run_v4_5b"):
        rep = sweep_bess_degradation_and_size(
            prof_df["wholesale_price_dollar_mwh"].tolist(),
            prof_df["site_load_mw"].tolist(),
            solver_cfg=solver_cfg,
        )
        st.session_state["res::v4_5b"] = (rep, pb)
    if "res::v4_5b" in st.session_state:
        rep, inp = st.session_state["res::v4_5b"]
        render_solver_status_banner("optimal")
        deg_df = pd.DataFrame([x.model_dump() for x in rep.degradation_frontier])
        sz_df = pd.DataFrame([x.model_dump() for x in rep.sizing_frontier])
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.line(deg_df, x="deg_cost_dollar_mwh", y="equivalent_cycles", markers=True, title="Daily Cycles vs. Wear Cost ($/MWh)"), use_container_width=True)
        c2.plotly_chart(px.bar(sz_df, x="capacity_mwh", y="net_savings_dollar", title="Daily Net Savings vs. Battery Size (MWh)"), use_container_width=True)
        render_export_bar("4.5b", "Volume 4", inp, solver_cfg.backend, "optimal", True, {"baseline_cost_dollar": rep.baseline_cost_dollar}, deg_df)

elif choice == "4.6 Smart EV Depot Charging LP (Ch 6)":
    ev_df, eb = load_or_upload_csv("v4_6_ev", "vol04/veridia_ev_depot_fleet.csv", "EV Fleet CSV")
    ev24_df, tb = load_or_upload_csv("v4_6_t", "vol04/veridia_ev_depot_24h.csv", "Depot 24h Tariff CSV")
    tx_lim = st.sidebar.slider("Transformer Limit (kW)", 280.0, 520.0, 340.0, 10.0)
    if st.button("Run Optimization", type="primary", key="run_v4_6"):
        res = solve_smart_ev_charging(ev_df, ev24_df["tariff_dollar_kwh"].tolist(), ev24_df["base_load_kw"].tolist(), transformer_limit_kw=tx_lim, solver_cfg=solver_cfg)
        st.session_state["res::v4_6"] = (res, eb + tb)
    if "res::v4_6" in st.session_state:
        res, inp = st.session_state["res::v4_6"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v4_6", {"Total Cost ($)": res.total_cost_dollar, "Peak Depot Load (kW)": res.peak_total_kw, "Transformer Limit (kW)": res.transformer_limit_kw})
        detail_df = pd.DataFrame({"hour": list(range(len(res.total_ev_load_kw))), "ev_load_kw": res.total_ev_load_kw, "base_load_kw": ev24_df["base_load_kw"].tolist()})
        st.plotly_chart(px.bar(detail_df, x="hour", y=["base_load_kw", "ev_load_kw"], title="Optimized EV Depot Load Stack (kW)"), use_container_width=True)
        render_export_bar("4.6", "Volume 4", inp, solver_cfg.backend, res.status, res.status.lower() == "optimal", {"peak_total_kw": res.peak_total_kw}, detail_df)

elif choice == "4.6b Unmanaged vs Smart & Tx Sweep (Ch 6)":
    ev_df, eb = load_or_upload_csv("v4_6b_ev", "vol04/veridia_ev_depot_fleet.csv", "EV Fleet CSV")
    ev24_df, tb = load_or_upload_csv("v4_6b_t", "vol04/veridia_ev_depot_24h.csv", "Depot 24h Tariff CSV")
    if st.button("Run Optimization", type="primary", key="run_v4_6b"):
        cmp = compare_unmanaged_vs_smart_ev_charging(ev_df, ev24_df["tariff_dollar_kwh"].tolist(), ev24_df["base_load_kw"].tolist(), transformer_limit_kw=340.0, solver_cfg=solver_cfg)
        st.session_state["res::v4_6b"] = (cmp, eb + tb)
    if "res::v4_6b" in st.session_state:
        cmp, inp = st.session_state["res::v4_6b"]
        render_solver_status_banner(cmp.smart_result.status)
        render_scenario_comparison(
            "v4_6b",
            {
                "Unmanaged Peak (kW)": cmp.unmanaged_peak_kw,
                "Smart Peak (kW)": cmp.smart_result.peak_total_kw,
                "Overload Avoided (kW)": cmp.unmanaged_overload_kw,
                "Daily Savings ($)": cmp.daily_savings_dollar,
            },
        )
        hours = list(range(len(ev24_df)))
        comp_df = pd.DataFrame({
            "hour": hours,
            "unmanaged_total_kw": [ev24_df["base_load_kw"].iloc[t] + cmp.unmanaged_ev_load_kw[t] for t in hours],
            "smart_total_kw": [ev24_df["base_load_kw"].iloc[t] + cmp.smart_result.total_ev_load_kw[t] for t in hours],
        })
        st.plotly_chart(px.line(comp_df, x="hour", y=["unmanaged_total_kw", "smart_total_kw"], markers=True, title="Unmanaged vs. Smart Charging Total Depot Load (kW)"), use_container_width=True)
        render_export_bar("4.6b", "Volume 4", inp, solver_cfg.backend, cmp.smart_result.status, True, {"daily_savings_dollar": cmp.daily_savings_dollar}, comp_df)

elif choice == "4.7 Solar + Storage Microgrid MPC (Ch 7)":
    mg_df, mb = load_or_upload_csv("v4_7_m", "vol04/veridia_microgrid_24h.csv", "Microgrid 24h CSV")
    horizon = st.sidebar.slider("MPC Horizon (h)", 4, 24, 12, 1)
    reserve = st.sidebar.slider("Islanding Reserve (kWh)", 10.0, 100.0, 40.0, 10.0)
    if st.button("Run Optimization", type="primary", key="run_v4_7"):
        res = simulate_microgrid_mpc(100.0, mg_df["load_kw"].tolist(), mg_df["pv_kw"].tolist(), mg_df["buy_tariff_dollar_kwh"].tolist(), mg_df["sell_tariff_dollar_kwh"].tolist(), horizon=horizon, e_reserve_kwh=reserve)
        st.session_state["res::v4_7"] = (res, mb)
    if "res::v4_7" in st.session_state:
        res, inp = st.session_state["res::v4_7"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v4_7", {"Net Cost ($)": res.total_net_cost_dollar, "Self-Consumption (%)": res.self_consumption_pct, "Min SoC (kWh)": res.min_soc_kwh})
        detail_df = pd.DataFrame({"hour": list(range(len(mg_df))), "import_kw": res.grid_import_kw, "export_kw": res.grid_export_kw, "soc_kwh": res.soc_kwh[:-1]})
        st.plotly_chart(px.line(detail_df, x="hour", y="soc_kwh", markers=True, title="Microgrid Battery State of Charge (kWh)"), use_container_width=True)
        render_export_bar("4.7", "Volume 4", inp, "scipy-highs", res.status, True, {"net_cost_dollar": res.total_net_cost_dollar}, detail_df)

elif choice == "4.7b MPC vs Rule-Based & Reserve Curve (Ch 7)":
    mg_df, mb = load_or_upload_csv("v4_7b_m", "vol04/veridia_microgrid_24h.csv", "Microgrid 24h CSV")
    if st.button("Run Optimization", type="primary", key="run_v4_7b"):
        cmp = compare_microgrid_mpc_vs_rule_based(
            100.0, mg_df["load_kw"].tolist(), mg_df["pv_kw"].tolist(),
            mg_df["buy_tariff_dollar_kwh"].tolist(), mg_df["sell_tariff_dollar_kwh"].tolist(),
            mg_df["noisy_load_kw"].tolist(), mg_df["noisy_pv_kw"].tolist(),
        )
        st.session_state["res::v4_7b"] = (cmp, mb)
    if "res::v4_7b" in st.session_state:
        cmp, inp = st.session_state["res::v4_7b"]
        render_solver_status_banner(cmp.mpc_perfect.status)
        render_scenario_comparison(
            "v4_7b",
            {
                "Rule-Based ($)": cmp.rule_based_cost_dollar,
                "MPC Perfect ($)": cmp.mpc_perfect.total_net_cost_dollar,
                "MPC Noisy ($)": cmp.mpc_noisy.total_net_cost_dollar,
                "Savings (%)": cmp.savings_pct,
            },
        )
        rdf = pd.DataFrame([x.model_dump() for x in cmp.reserve_curve])
        st.plotly_chart(px.line(rdf, x="e_reserve_kwh", y="total_net_cost_dollar", markers=True, title="Daily Net Cost vs. Islanding Reserve Buffer (kWh)"), use_container_width=True)
        render_export_bar("4.7b", "Volume 4", inp, "scipy-highs", "optimal", True, {"savings_vs_rule_based_dollar": cmp.savings_vs_rule_based_dollar}, rdf)

elif choice == "4.8 Renewable Capacity Expansion LP (Ch 8)":
    cap_df, cb = load_or_upload_csv("v4_8_c", "vol04/veridia_capacity_24h.csv", "24-Slice Capacity CSV")
    max_co2 = st.sidebar.slider("Max CO2 Intensity (kg/MWh)", 0.0, 250.0, 80.0, 10.0)
    if st.button("Run Optimization", type="primary", key="run_v4_8"):
        res = solve_renewable_capacity_expansion(cap_df["demand_mw"].tolist(), cap_df["solar_cf"].tolist(), cap_df["wind_cf"].tolist(), hour_weight=365.0, max_carbon_intensity_kg_mwh=max_co2, solver_cfg=solver_cfg)
        st.session_state["res::v4_8"] = (res, cb + f":co2={max_co2}".encode())
    if "res::v4_8" in st.session_state:
        res, inp = st.session_state["res::v4_8"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v4_8", {"Solar (MW)": res.solar_mw, "Wind (MW)": res.wind_mw, "BESS (MWh)": res.bess_mwh, "Renewable (%)": res.renewable_share_pct})
        detail_df = pd.DataFrame([{"tech": "Solar MW", "val": res.solar_mw}, {"tech": "Wind MW", "val": res.wind_mw}, {"tech": "Firm MW", "val": res.firm_mw}, {"tech": "BESS MWh", "val": res.bess_mwh}])
        st.plotly_chart(px.bar(detail_df, x="tech", y="val", title="Optimal Capacity Mix"), use_container_width=True)
        render_export_bar("4.8", "Volume 4", inp, solver_cfg.backend, res.status, res.status.lower() == "optimal", {"annual_cost_dollar": res.total_annual_cost_dollar}, detail_df)

elif choice == "4.8b Decarbonization & Abatement Frontier (Ch 8)":
    cap_df, cb = load_or_upload_csv("v4_8b_c", "vol04/veridia_capacity_24h.csv", "24-Slice Capacity CSV")
    if st.button("Run Optimization", type="primary", key="run_v4_8b"):
        pts = sweep_decarbonization_frontier(cap_df["demand_mw"].tolist(), cap_df["solar_cf"].tolist(), cap_df["wind_cf"].tolist(), solver_cfg=solver_cfg)
        st.session_state["res::v4_8b"] = (pts, cb)
    if "res::v4_8b" in st.session_state:
        pts, inp = st.session_state["res::v4_8b"]
        render_solver_status_banner("optimal")
        fdf = pd.DataFrame([x.model_dump() for x in pts])
        st.plotly_chart(px.line(fdf, x="max_carbon_intensity_kg_mwh", y="total_annual_cost_dollar", markers=True, title="Annualized System Cost vs. CO2-Intensity Cap ($/yr)"), use_container_width=True)
        st.dataframe(fdf, use_container_width=True, hide_index=True)
        render_export_bar("4.8b", "Volume 4", inp, solver_cfg.backend, "optimal", True, {"points": len(pts)}, fdf)

elif choice == "4.9 Transmission Expansion TEP MILP (Ch 9)":
    buses_df, bb = load_or_upload_csv("v4_9_b", "vol04/veridia_power_buses.csv", "Buses CSV")
    lines_df, lb = load_or_upload_csv("v4_9_l", "vol04/veridia_power_lines.csv", "Lines CSV")
    cand_df, cb = load_or_upload_csv("v4_9_c", "vol04/veridia_candidate_lines.csv", "Candidate Lines CSV")
    gens_df, gb = load_or_upload_csv("v4_9_g", "vol04/veridia_power_generators.csv", "Generators CSV")
    if st.button("Run Optimization", type="primary", key="run_v4_9"):
        res = solve_transmission_expansion(buses_df, lines_df, cand_df, gens_df, solver_cfg=solver_cfg)
        st.session_state["res::v4_9"] = (res, bb + lb + cb + gb)
    if "res::v4_9" in st.session_state:
        res, inp = st.session_state["res::v4_9"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v4_9", {"Annual CapEx ($)": res.annual_capex_dollar, "Annual OpEx ($)": res.annual_opex_dollar, "Net Savings ($/yr)": res.net_annual_savings_dollar})
        detail_df = pd.DataFrame([{"line_id": k, "flow_mw": v} for k, v in res.candidate_flows_mw.items()]) if res.candidate_flows_mw else pd.DataFrame([{"note": "No new lines needed"}])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("4.9", "Volume 4", inp, solver_cfg.backend, res.status, res.status.lower() in {"optimal", "feasible"}, {"built": ",".join(res.built_lines)}, detail_df)

elif choice == "4.9b TEP Budget Frontier & LMP Convergence (Ch 9)":
    buses_df, bb = load_or_upload_csv("v4_9b_b", "vol04/veridia_power_buses.csv", "Buses CSV")
    lines_df, lb = load_or_upload_csv("v4_9b_l", "vol04/veridia_power_lines.csv", "Lines CSV")
    cand_df, cb = load_or_upload_csv("v4_9b_c", "vol04/veridia_candidate_lines.csv", "Candidate Lines CSV")
    gens_df, gb = load_or_upload_csv("v4_9b_g", "vol04/veridia_power_generators.csv", "Generators CSV")
    if st.button("Run Optimization", type="primary", key="run_v4_9b"):
        rep = sweep_tep_budget_and_congestion(buses_df, lines_df, cand_df, gens_df, solver_cfg=solver_cfg)
        st.session_state["res::v4_9b"] = (rep, bb + lb + cb + gb)
    if "res::v4_9b" in st.session_state:
        rep, inp = st.session_state["res::v4_9b"]
        render_solver_status_banner(rep.optimal_tep.status)
        render_scenario_comparison("v4_9b", {"Pre-TEP LMP Spread ($/MWh)": rep.baseline_lmp_spread_dollar_mwh, "Post-TEP LMP Spread ($/MWh)": rep.post_tep_lmp_spread_dollar_mwh})
        lmp_df = pd.DataFrame({"bus_id": list(rep.baseline_lmps_dollar_mwh.keys()), "before_tep": list(rep.baseline_lmps_dollar_mwh.values()), "after_tep": [rep.post_tep_lmps_dollar_mwh[k] for k in rep.baseline_lmps_dollar_mwh]})
        st.plotly_chart(px.bar(lmp_df.melt(id_vars="bus_id"), x="bus_id", y="value", color="variable", barmode="group", title="Nodal LMP Convergence: Before vs. After TEP ($/MWh)"), use_container_width=True)
        render_export_bar("4.9b", "Volume 4", inp, solver_cfg.backend, rep.optimal_tep.status, True, {"post_spread": rep.post_tep_lmp_spread_dollar_mwh}, lmp_df)

elif choice == "4.10 Grid Asset Renewal MILP (Ch 10)":
    ga_df, ab = load_or_upload_csv("v4_10_a", "vol04/veridia_grid_assets.csv", "Grid Assets CSV")
    budget = st.sidebar.slider("Annual Budget ($)", 400_000.0, 2_000_000.0, 1_100_000.0, 50_000.0)
    if st.button("Run Optimization", type="primary", key="run_v4_10"):
        res = solve_grid_asset_renewal(ga_df, annual_budget_dollar=budget, horizon_years=10, solver_cfg=solver_cfg)
        st.session_state["res::v4_10"] = (res, ab)
    if "res::v4_10" in st.session_state:
        res, inp = st.session_state["res::v4_10"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v4_10", {"Total Spend ($)": res.total_spend_dollar, "Risk Before ($)": res.risk_cost_before_dollar, "Risk Reduction (%)": res.risk_reduction_pct})
        detail_df = pd.DataFrame([s.model_dump() for s in res.schedule]) if res.schedule else pd.DataFrame([{"note": "none"}])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("4.10", "Volume 4", inp, solver_cfg.backend, res.status, res.status.lower() in {"optimal", "feasible"}, {"risk_reduction_pct": res.risk_reduction_pct}, detail_df)

elif choice == "4.10b Budget Frontier vs Greedy (Ch 10)":
    ga_df, ab = load_or_upload_csv("v4_10b_a", "vol04/veridia_grid_assets.csv", "Grid Assets CSV")
    if st.button("Run Optimization", type="primary", key="run_v4_10b"):
        pts = sweep_grid_renewal_budget_frontier(ga_df, solver_cfg=solver_cfg)
        st.session_state["res::v4_10b"] = (pts, ab)
    if "res::v4_10b" in st.session_state:
        pts, inp = st.session_state["res::v4_10b"]
        render_solver_status_banner("optimal")
        fdf = pd.DataFrame([x.model_dump() for x in pts])
        st.plotly_chart(px.line(fdf, x="annual_budget_dollar", y=["risk_reduction_pct", "greedy_risk_reduction_pct"], markers=True, title="10-Year Risk Reduction (%): MILP Optimal vs. Greedy"), use_container_width=True)
        render_export_bar("4.10b", "Volume 4", inp, solver_cfg.backend, "optimal", True, {"points": len(pts)}, fdf)

elif choice == "4.11 Stochastic Renewable Dispatch LP (Ch 11)":
    gens_df, gb = load_or_upload_csv("v4_11_g", "vol04/veridia_power_generators.csv", "Generators CSV")
    sc_df, sb = load_or_upload_csv("v4_11_s", "vol04/veridia_renewable_scenarios.csv", "Renewable Scenarios CSV")
    if st.button("Run Optimization", type="primary", key="run_v4_11"):
        res = solve_stochastic_renewable_dispatch(gens_df, sc_df, load_mw=420.0, solver_cfg=solver_cfg)
        st.session_state["res::v4_11"] = (res, gb + sb)
    if "res::v4_11" in st.session_state:
        res, inp = st.session_state["res::v4_11"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v4_11", {"RP Cost ($/h)": res.expected_total_cost_dollar_h, "EEV ($/h)": res.eev_cost_dollar_h, "VSS Savings ($/h)": res.vss_savings_dollar_h, "EVPI ($/h)": res.evpi_dollar_h})
        detail_df = pd.DataFrame([x.model_dump() for x in res.scenario_outcomes])
        st.plotly_chart(px.bar(detail_df, x="scenario_id", y=["reserve_up_mw", "curtailment_mw"], barmode="group", title="Recourse Reserve & Curtailment by Scenario (MW)"), use_container_width=True)
        render_export_bar("4.11", "Volume 4", inp, solver_cfg.backend, res.status, res.status.lower() == "optimal", {"vss_savings_dollar_h": res.vss_savings_dollar_h}, detail_df)

elif choice == "4.11b CVaR Risk-Averse Dispatch Frontier (Ch 11)":
    gens_df, gb = load_or_upload_csv("v4_11b_g", "vol04/veridia_power_generators.csv", "Generators CSV")
    sc_df, sb = load_or_upload_csv("v4_11b_s", "vol04/veridia_renewable_scenarios.csv", "Renewable Scenarios CSV")
    alpha = st.sidebar.slider("CVaR Confidence (alpha)", 0.60, 0.95, 0.80, 0.05)
    if st.button("Run Optimization", type="primary", key="run_v4_11b"):
        frontier = sweep_dispatch_risk_frontier(gens_df, sc_df, load_mw=420.0, alpha=alpha, solver_cfg=solver_cfg)
        cvar_mid = solve_cvar_stochastic_dispatch(gens_df, sc_df, load_mw=420.0, alpha=alpha, risk_weight=0.5, solver_cfg=solver_cfg)
        st.session_state["res::v4_11b"] = (frontier, cvar_mid, gb + sb)
    if "res::v4_11b" in st.session_state:
        frontier, cvar_mid, inp = st.session_state["res::v4_11b"]
        render_solver_status_banner(cvar_mid.status)
        render_scenario_comparison("v4_11b", {"Expected Cost (w=0.5)": cvar_mid.expected_cost_dollar_h, "CVaR Cost (w=0.5)": cvar_mid.cvar_cost_dollar_h})
        fdf = pd.DataFrame([x.model_dump() for x in frontier])
        st.plotly_chart(px.line(fdf, x="cvar_cost_dollar_h", y="expected_cost_dollar_h", markers=True, text="risk_weight", title="Expected Cost vs. Tail Risk (CVaR) Efficient Frontier"), use_container_width=True)
        render_export_bar("4.11b", "Volume 4", inp, solver_cfg.backend, cvar_mid.status, True, {"cvar_cost_dollar_h": cvar_mid.cvar_cost_dollar_h}, fdf)

elif choice == "4.12 Safe Grid Dispatch Shield QP (Ch 12)":
    p1 = st.sidebar.slider("Raw Inverter 1 (MW)", -6.0, 9.0, 6.5, 0.5)
    p2 = st.sidebar.slider("Raw Inverter 2 (MW)", -6.0, 9.0, 6.0, 0.5)
    if st.button("Run Optimization", type="primary", key="run_v4_12"):
        res = project_safe_grid_dispatch([p1, p2], [-5.0, -5.0], [8.0, 8.0], 8.0, 9.0)
        st.session_state["res::v4_12"] = (res, json.dumps({"p": [p1, p2]}).encode("utf-8"))
    if "res::v4_12" in st.session_state:
        res, inp = st.session_state["res::v4_12"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v4_12", {"Net Power (MW)": res.net_power_mw, "Intervention Norm (MW)": res.intervention_norm_mw})
        detail_df = pd.DataFrame({"inverter": ["INV1", "INV2"], "raw_mw": res.raw_dispatch_mw, "safe_mw": res.safe_dispatch_mw})
        st.plotly_chart(px.bar(detail_df.melt(id_vars="inverter"), x="inverter", y="value", color="variable", barmode="group", title="Raw RL vs. Grid-Safe Inverter Dispatch (MW)"), use_container_width=True)
        render_export_bar("4.12", "Volume 4", inp, "scipy-SLSQP", res.status, True, {"was_modified": res.was_modified}, detail_df, safety_shield_intervened=res.was_modified)

elif choice == "4.12b 24-Hour Safe RL Inverter Episode (Ch 12)":
    rl_df, rb = load_or_upload_csv("v4_12b_r", "vol04/veridia_rl_grid_episode_24h.csv", "24h RL Episode CSV")
    if st.button("Run Optimization", type="primary", key="run_v4_12b"):
        ep = simulate_grid_shield_episode(
            rl_df["raw_inv1_mw"].tolist(), rl_df["raw_inv2_mw"].tolist(),
            rl_df["load_mw"].tolist(), rl_df["pv_mw"].tolist(), rl_df["price_dollar_mwh"].tolist(),
        )
        st.session_state["res::v4_12b"] = (ep, rb)
    if "res::v4_12b" in st.session_state:
        ep, inp = st.session_state["res::v4_12b"]
        render_solver_status_banner(ep.status)
        render_scenario_comparison(
            "v4_12b",
            {
                "Interventions (h)": float(ep.interventions_count),
                "Violations Prevented": float(ep.raw_violations_prevented),
                "Max Safe Import (MW)": ep.max_safe_import_mw,
                "Max Safe Export (MW)": ep.max_safe_export_mw,
            },
        )
        sdf = pd.DataFrame([s.model_dump() for s in ep.steps])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sdf["hour"], y=sdf["net_feeder_raw_mw"], name="Raw RL Net Feeder (MW)", line=dict(dash="dash", color="#DC2626")))
        fig.add_trace(go.Scatter(x=sdf["hour"], y=sdf["net_feeder_safe_mw"], name="Shielded Safe Feeder (MW)", line=dict(width=3, color="#059669")))
        fig.update_layout(title="24-Hour Raw RL vs. QP-Shielded Net Feeder Flow (MW)", xaxis_title="Hour", yaxis_title="MW (+Export / -Import)")
        st.plotly_chart(fig, use_container_width=True)
        render_export_bar("4.12b", "Volume 4", inp, "scipy-SLSQP", ep.status, True, {"violations_prevented": ep.raw_violations_prevented}, sdf, safety_shield_intervened=ep.interventions_count > 0)
