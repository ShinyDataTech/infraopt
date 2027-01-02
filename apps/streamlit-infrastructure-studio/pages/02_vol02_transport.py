"""Volume 2: Transportation & Mobility Optimization Studio."""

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
from infraopt.transport import (  # noqa: E402
    compare_bundled_vs_unbundled_mrr,
    compute_first_best_tolls,
    demo_braess_paradox,
    estimate_gravity_od_matrix,
    evaluate_cordon_toll,
    evaluate_workzone_rerouting_impact,
    project_safe_ramp_metering,
    run_demand_sensitivity_poa,
    screen_capacity_upgrades,
    simulate_intersection_mpc_horizon,
    simulate_shielded_corridor_episode,
    solve_budgeted_dndp_portfolio,
    solve_corridor_mrr,
    solve_crew_set_cover,
    solve_cvar_drt_fleet,
    solve_cvrptw,
    solve_ev_vrptw,
    solve_intersection_mpc_step,
    solve_maxband_corridor,
    solve_stochastic_drt_fleet,
    solve_traffic_assignment,
    solve_transit_frequencies,
    solve_turn_penalty_dual_graph,
    solve_vehicle_blocking_and_crew,
    solve_workzone_schedule,
    square_root_frequency_baseline,
    sweep_drt_risk_frontier,
    sweep_maxband_cycle_speed,
    sweep_mrr_budget,
    sweep_transit_fleet_pareto,
    validate_and_skim_od,
)

st.set_page_config(page_title="Vol 2 · Transport", layout="wide")
st.title("Volume 2: Transportation & Mobility (`infraopt-transport`)")
st.caption("Veridia Regional Infrastructure Authority (VRIA) · All financial values in Dollar ($)")

solver_cfg = render_solver_config_sidebar("vol02")
recipes = [
    "2.1 OD Skim & Connectivity (Ch 1)",
    "2.1b Dual Turn Graph & Gravity OD (Ch 1)",
    "2.2 Static Assignment UE vs SO (Ch 2)",
    "2.2b Demand Sweep & Braess Paradox (Ch 2)",
    "2.3 Marginal-Cost Tolls & Upgrade Screener (Ch 3)",
    "2.3b Cordon Pricing & Budgeted DNDP (Ch 3)",
    "2.4 MAXBAND Green Wave (Ch 4)",
    "2.4b Cycle/Speed Sweep Heatmap (Ch 4)",
    "2.5 Adaptive Signal MPC Step (Ch 5)",
    "2.5b Closed-Loop MPC vs Fixed-Time (Ch 5)",
    "2.6 Fleet CVRPTW (OR-Tools) (Ch 6)",
    "2.6b EV Fleet Range & CO2 Audit (Ch 6)",
    "2.7 Transit Frequency Setting (Ch 7)",
    "2.7b Fleet Pareto & Sqrt Baseline (Ch 7)",
    "2.8 Crew Rostering CP-SAT (Ch 8)",
    "2.8b Vehicle Blocking + Crew Cover (Ch 8)",
    "2.9 Corridor MR&R MILP (Ch 9)",
    "2.9b Bundled vs Unbundled MR&R (Ch 9)",
    "2.10 Work-Zone Scheduler CP-SAT (Ch 10)",
    "2.10b Detour-Coupled Work-Zone Pareto (Ch 10)",
    "2.11 Stochastic DRT Fleet (Ch 11)",
    "2.11b CVaR Risk-Averse DRT & EVPI (Ch 11)",
    "2.12 Safe Ramp Metering Shield (Ch 12)",
    "2.12b Multi-Step Safe RL Corridor Episode (Ch 12)",
]
choice = st.sidebar.selectbox("Select Recipe", recipes, key="vol02_recipe")

if choice == "2.1 OD Skim & Connectivity (Ch 1)":
    links_df, lb = load_or_upload_csv("v2_1_l", "vol02/veridia_road_links.csv", "Road Links CSV")
    od_df, ob = load_or_upload_csv("v2_1_o", "vol02/veridia_od_matrix.csv", "OD Matrix CSV")
    if st.button("Run Optimization", type="primary", key="run_v2_1"):
        rep = validate_and_skim_od(links_df, od_df)
        st.session_state["res::v2_1"] = (rep, lb + ob)
    if "res::v2_1" in st.session_state:
        rep, inp = st.session_state["res::v2_1"]
        render_solver_status_banner("ok" if not rep.unreachable_pairs else "failed", label="Skim Status")
        render_scenario_comparison("v2_1", {"Total Trips (vph)": rep.total_trips_vph, "Free-Flow VHT": rep.free_flow_vht})
        detail_df = pd.DataFrame(rep.skim_df_records)
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("2.1", "Volume 2", inp, "networkx", "ok", len(rep.unreachable_pairs) == 0, {"free_flow_vht": rep.free_flow_vht}, detail_df)

elif choice == "2.1b Dual Turn Graph & Gravity OD (Ch 1)":
    links_df, lb = load_or_upload_csv("v2_1b_l", "vol02/veridia_road_links.csv", "Road Links CSV")
    turns_df, tb = load_or_upload_csv("v2_1b_t", "vol02/veridia_turns.csv", "Turn Rules CSV")
    beta = st.sidebar.slider("Gravity Friction Beta", 0.02, 0.20, 0.08, 0.01)
    if st.button("Run Optimization", type="primary", key="run_v2_1b"):
        dual = solve_turn_penalty_dual_graph(links_df, turns_df, origin="N1", destination="N5")
        grav = estimate_gravity_od_matrix(
            zones=["Harbor", "Civic", "Midtown", "Westring"],
            productions=[650.0, 520.0, 480.0, 350.0],
            attractions=[480.0, 620.0, 500.0, 400.0],
            impedance_min=[[0, 8, 12, 18], [8, 0, 7, 15], [12, 7, 0, 11], [18, 15, 11, 0]],
            beta=beta,
        )
        st.session_state["res::v2_1b"] = (dual, grav, lb + tb)
    if "res::v2_1b" in st.session_state:
        dual, grav, inp = st.session_state["res::v2_1b"]
        render_solver_status_banner("ok", label="Dual & Gravity Status")
        render_scenario_comparison("v2_1b", {"Primal Time (min)": dual.primal_time_min, "Dual Time (min)": dual.dual_time_min, "Turn Delay (min)": dual.turn_penalty_added_min})
        st.write(f"**Primal Path:** `{' → '.join(dual.primal_path_nodes)}` | **Dual Path:** `{' → '.join(dual.dual_path_nodes)}` (changed: `{dual.route_changed}`)")
        detail_df = pd.DataFrame(grav.od_records)
        st.plotly_chart(px.imshow(grav.od_matrix, x=grav.zones, y=grav.zones, text_auto=True, title="Estimated Gravity OD Matrix (vph)"), use_container_width=True)
        render_export_bar("2.1b", "Volume 2", inp, "networkx-furness", "ok", True, {"dual_time_min": dual.dual_time_min, "max_balance_error": grav.max_balance_error}, detail_df)

elif choice == "2.2 Static Assignment UE vs SO (Ch 2)":
    links_df, lb = load_or_upload_csv("v2_2_l", "vol02/veridia_road_links.csv", "Road Links CSV")
    od_df, ob = load_or_upload_csv("v2_2_o", "vol02/veridia_od_matrix.csv", "OD Matrix CSV")
    mult = st.sidebar.slider("Demand Multiplier", 0.5, 1.8, 1.0, 0.1)
    od_mod = od_df.copy()
    od_mod["trips_vph"] = od_mod["trips_vph"] * mult
    if st.button("Run Optimization", type="primary", key="run_v2_2"):
        ue = solve_traffic_assignment(links_df, od_mod, mode="UE")
        so = solve_traffic_assignment(links_df, od_mod, mode="SO")
        st.session_state["res::v2_2"] = (ue, so, lb + ob)
    if "res::v2_2" in st.session_state:
        ue, so, inp = st.session_state["res::v2_2"]
        poa = ue.total_vht / so.total_vht if so.total_vht > 0 else 1.0
        render_solver_status_banner("optimal")
        render_scenario_comparison("v2_2", {"UE VHT": ue.total_vht, "SO VHT": so.total_vht, "Price of Anarchy": round(poa, 4), "Max V/C (UE)": ue.max_vc_ratio})
        detail_df = pd.DataFrame([{"link_id": k, "UE_flow_vph": ue.link_flows_vph[k], "SO_flow_vph": so.link_flows_vph[k], "UE_vc": ue.link_vc_ratios[k]} for k in ue.link_flows_vph])
        st.plotly_chart(px.bar(detail_df.melt(id_vars="link_id", value_vars=["UE_flow_vph", "SO_flow_vph"]), x="link_id", y="value", color="variable", barmode="group", title="UE vs SO Link Flows (vph)"), use_container_width=True)
        render_export_bar("2.2", "Volume 2", inp, "scipy-frank-wolfe", "optimal", True, {"ue_vht": ue.total_vht, "so_vht": so.total_vht, "poa": round(poa, 4)}, detail_df)

elif choice == "2.2b Demand Sweep & Braess Paradox (Ch 2)":
    links_df, lb = load_or_upload_csv("v2_2b_l", "vol02/veridia_road_links.csv", "Road Links CSV")
    od_df, ob = load_or_upload_csv("v2_2b_o", "vol02/veridia_od_matrix.csv", "OD Matrix CSV")
    bdemand = st.sidebar.slider("Braess Demand (vph)", 2000.0, 5000.0, 4000.0, 250.0)
    if st.button("Run Optimization", type="primary", key="run_v2_2b"):
        sweep = run_demand_sensitivity_poa(links_df, od_df)
        braess = demo_braess_paradox(bdemand)
        st.session_state["res::v2_2b"] = (sweep, braess, lb + ob)
    if "res::v2_2b" in st.session_state:
        sweep, braess, inp = st.session_state["res::v2_2b"]
        render_solver_status_banner("optimal")
        render_scenario_comparison("v2_2b", {"No-Bridge UE (min)": braess.ue_time_without_bridge_min, "With-Bridge UE (min)": braess.ue_time_with_bridge_min, "Paradox Penalty (%)": braess.paradox_penalty_pct})
        detail_df = pd.DataFrame([p.model_dump() for p in sweep])
        st.plotly_chart(px.line(detail_df, x="multiplier", y=["ue_vht", "so_vht"], markers=True, title="Veridia Bay Demand Sweep: UE vs SO Total VHT"), use_container_width=True)
        render_export_bar("2.2b", "Volume 2", inp, "scipy-frank-wolfe", "optimal", True, {"paradox_penalty_pct": braess.paradox_penalty_pct}, detail_df)

elif choice == "2.3 Marginal-Cost Tolls & Upgrade Screener (Ch 3)":
    links_df, lb = load_or_upload_csv("v2_3_l", "vol02/veridia_road_links.csv", "Road Links CSV")
    od_df, ob = load_or_upload_csv("v2_3_o", "vol02/veridia_od_matrix.csv", "OD Matrix CSV")
    cands_df, cb = load_or_upload_csv("v2_3_c", "vol02/veridia_upgrade_candidates.csv", "Candidates CSV")
    vot = st.sidebar.slider("Value of Time ($/h)", 15.0, 60.0, 28.0, 1.0)
    if st.button("Run Optimization", type="primary", key="run_v2_3"):
        tolls = compute_first_best_tolls(links_df, od_df, vot_dollar_per_h=vot)
        upgs = screen_capacity_upgrades(links_df, od_df, cands_df, vot_dollar_per_h=vot)
        st.session_state["res::v2_3"] = (tolls, upgs, lb + ob + cb)
    if "res::v2_3" in st.session_state:
        tolls, upgs, inp = st.session_state["res::v2_3"]
        render_solver_status_banner("optimal")
        render_scenario_comparison("v2_3", {"Price of Anarchy": tolls.price_of_anarchy, "Annual Benefit ($)": tolls.annual_benefit_dollar})
        detail_df = pd.DataFrame([u.model_dump() for u in upgs])
        st.plotly_chart(px.bar(detail_df, x="link_id", y="bcr_proxy", title="Capacity Upgrade Screening (BCR Proxy)"), use_container_width=True)
        render_export_bar("2.3", "Volume 2", inp, "scipy-frank-wolfe", "optimal", True, {"annual_benefit_dollar": tolls.annual_benefit_dollar}, detail_df)

elif choice == "2.3b Cordon Pricing & Budgeted DNDP (Ch 3)":
    links_df, lb = load_or_upload_csv("v2_3b_l", "vol02/veridia_road_links.csv", "Road Links CSV")
    od_df, ob = load_or_upload_csv("v2_3b_o", "vol02/veridia_od_matrix.csv", "OD Matrix CSV")
    cands_df, cb = load_or_upload_csv("v2_3b_c", "vol02/veridia_upgrade_candidates.csv", "Candidates CSV")
    budget = st.sidebar.slider("Capital Budget ($)", 2_000_000.0, 6_000_000.0, 4_000_000.0, 250_000.0)
    if st.button("Run Optimization", type="primary", key="run_v2_3b"):
        cordon = evaluate_cordon_toll(links_df, od_df, cordon_link_ids=["L06", "L07", "L10"])
        dndp = solve_budgeted_dndp_portfolio(links_df, od_df, cands_df, budget_dollar=budget)
        st.session_state["res::v2_3b"] = (cordon, dndp, lb + ob + cb)
    if "res::v2_3b" in st.session_state:
        cordon, dndp, inp = st.session_state["res::v2_3b"]
        render_solver_status_banner("optimal")
        render_scenario_comparison("v2_3b", {"Opt Cordon Toll ($)": cordon.optimal_cordon_toll_dollar, "First-Best Captured (%)": cordon.pct_first_best_captured, "Opt DNDP VHT Saved": dndp.optimal_vht_saved})
        detail_df = pd.DataFrame([p.model_dump() for p in cordon.curve])
        st.plotly_chart(px.line(detail_df, x="toll_dollar", y="annual_welfare_gain_dollar", markers=True, title="Cordon Toll Rate vs. Annual Welfare Gain ($)"), use_container_width=True)
        render_export_bar("2.3b", "Volume 2", inp, "scipy-frank-wolfe", "optimal", True, {"optimal_links": ",".join(dndp.optimal_links), "greedy_links": ",".join(dndp.greedy_links)}, detail_df)

elif choice == "2.4 MAXBAND Green Wave (Ch 4)":
    sigs_df, sb = load_or_upload_csv("v2_4_s", "vol02/veridia_civic_signals.csv", "Signals CSV")
    cycle_s = st.sidebar.slider("Cycle Length (s)", 60.0, 120.0, 90.0, 5.0)
    speed_kmh = st.sidebar.slider("Design Speed (km/h)", 35.0, 70.0, 50.0, 5.0)
    if st.button("Run Optimization", type="primary", key="run_v2_4"):
        res = solve_maxband_corridor(sigs_df, cycle_length_s=cycle_s, design_speed_kmh=speed_kmh, solver_cfg=solver_cfg)
        st.session_state["res::v2_4"] = (res, sb)
    if "res::v2_4" in st.session_state:
        res, inp = st.session_state["res::v2_4"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v2_4", {"Outbound Band (s)": res.outbound_band_s, "Inbound Band (s)": res.inbound_band_s, "Efficiency (%)": res.bandwidth_efficiency_pct})
        fig = go.Figure()
        for row in sigs_df.sort_values("distance_m").itertuples(index=False):
            off = res.offsets_s.get(str(row.signal_id), 0.0)
            green_s = cycle_s * (1.0 - float(row.red_fraction))
            fig.add_trace(go.Scatter(x=[off, off + green_s], y=[float(row.distance_m), float(row.distance_m)], mode="lines", line=dict(color="green", width=10), name=str(row.signal_id)))
        fig.update_layout(title="Civic Spine MAXBAND Time-Space Diagram", xaxis_title="Time (s)", yaxis_title="Distance (m)")
        st.plotly_chart(fig, use_container_width=True)
        detail_df = pd.DataFrame([{"signal_id": k, "offset_s": v} for k, v in res.offsets_s.items()])
        render_export_bar("2.4", "Volume 2", inp, solver_cfg.backend, res.status, res.status == "optimal", {"outbound_band_s": res.outbound_band_s, "efficiency_pct": res.bandwidth_efficiency_pct}, detail_df)

elif choice == "2.4b Cycle/Speed Sweep Heatmap (Ch 4)":
    sigs_df, sb = load_or_upload_csv("v2_4b_s", "vol02/veridia_civic_signals.csv", "Signals CSV")
    out_w = st.sidebar.slider("Outbound Priority Weight", 0.3, 0.8, 0.5, 0.1)
    if st.button("Run Optimization", type="primary", key="run_v2_4b"):
        grid = sweep_maxband_cycle_speed(sigs_df, outbound_weight=out_w, symmetric_bands=(abs(out_w - 0.5) < 1e-6), solver_cfg=solver_cfg)
        st.session_state["res::v2_4b"] = (grid, sb)
    if "res::v2_4b" in st.session_state:
        grid, inp = st.session_state["res::v2_4b"]
        render_solver_status_banner("optimal")
        detail_df = pd.DataFrame([g.model_dump() for g in grid])
        piv = detail_df.pivot(index="cycle_length_s", columns="design_speed_kmh", values="efficiency_pct")
        st.plotly_chart(px.imshow(piv, text_auto=True, title="MAXBAND Bandwidth Efficiency (%) vs Cycle & Speed"), use_container_width=True)
        render_export_bar("2.4b", "Volume 2", inp, solver_cfg.backend, "optimal", True, {"best_eff_pct": float(detail_df["efficiency_pct"].max())}, detail_df)

elif choice == "2.5 Adaptive Signal MPC Step (Ch 5)":
    q1 = st.sidebar.slider("Approach 1 Queue (veh)", 0.0, 20.0, 10.0, 1.0)
    q2 = st.sidebar.slider("Approach 2 Queue (veh)", 0.0, 20.0, 3.0, 1.0)
    if st.button("Run Optimization", type="primary", key="run_v2_5"):
        res = solve_intersection_mpc_step([q1, q2], [18.0, 18.0], [0.18, 0.11], [0.5, 0.5])
        st.session_state["res::v2_5"] = (res, json.dumps({"q": [q1, q2]}).encode("utf-8"))
    if "res::v2_5" in st.session_state:
        res, inp = st.session_state["res::v2_5"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v2_5", {"Green 1 (s)": res.green_times_s[0], "Green 2 (s)": res.green_times_s[1], "Peak Occ (%)": res.peak_occupancy_pct})
        detail_df = pd.DataFrame({"approach": ["A1", "A2"], "green_s": res.green_times_s, "next_queue_veh": res.predicted_final_queues_veh})
        st.plotly_chart(px.bar(detail_df, x="approach", y="green_s", title="Recommended Green Splits (s)"), use_container_width=True)
        render_export_bar("2.5", "Volume 2", inp, "cvxpy-osqp", res.status, True, {"peak_occ_pct": res.peak_occupancy_pct}, detail_df)

elif choice == "2.5b Closed-Loop MPC vs Fixed-Time (Ch 5)":
    surge = st.sidebar.slider("Incident Surge Arrival (veh/s)", 0.20, 0.36, 0.28, 0.02)
    if st.button("Run Optimization", type="primary", key="run_v2_5b"):
        arr = [[0.14, 0.12]] * 3 + [[surge, 0.11]] * 4 + [[0.14, 0.12]] * 5
        sim = simulate_intersection_mpc_horizon([6.0, 4.0], [18.0, 18.0], arr, [0.5, 0.5])
        st.session_state["res::v2_5b"] = (sim, json.dumps({"surge": surge}).encode("utf-8"))
    if "res::v2_5b" in st.session_state:
        sim, inp = st.session_state["res::v2_5b"]
        render_solver_status_banner("optimal")
        render_scenario_comparison("v2_5b", {"MPC Delay (veh-cyc)": sim.total_delay_mpc_veh_cycles, "Fixed Delay (veh-cyc)": sim.total_delay_fixed_veh_cycles, "Delay Reduction (%)": sim.delay_reduction_pct})
        detail_df = pd.DataFrame([{"cycle": s.cycle, "mpc_occ_pct": s.mpc_max_occ_pct, "fixed_occ_pct": s.fixed_max_occ_pct, "green_a1_s": s.mpc_green_s[0]} for s in sim.steps])
        st.plotly_chart(px.line(detail_df, x="cycle", y=["mpc_occ_pct", "fixed_occ_pct"], markers=True, title="Peak Queue Occupancy (%): Adaptive MPC vs Fixed-Time"), use_container_width=True)
        render_export_bar("2.5b", "Volume 2", inp, "cvxpy-osqp", "optimal", True, {"delay_reduction_pct": sim.delay_reduction_pct}, detail_df)

elif choice == "2.6 Fleet CVRPTW (OR-Tools) (Ch 6)":
    tlim = st.sidebar.slider("OR-Tools Time Limit (s)", 1, 15, 3, 1)
    dist = [[0, 2500, 3500, 4200, 1800], [2500, 0, 1600, 3800, 2200], [3500, 1600, 0, 2100, 3100], [4200, 3800, 2100, 0, 3900], [1800, 2200, 3100, 3900, 0]]
    tmat = [[d // 450 for d in r] for r in dist]
    if st.button("Run Optimization", type="primary", key="run_v2_6"):
        res = solve_cvrptw(dist, tmat, [0, 4, 5, 4, 3], [(0, 180)] * 5, [10, 10], time_limit_s=tlim)
        st.session_state["res::v2_6"] = (res, json.dumps(dist).encode("utf-8"))
    if "res::v2_6" in st.session_state:
        res, inp = st.session_state["res::v2_6"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v2_6", {"Total Distance (km)": res.total_distance_km, "Vehicles Used": float(res.vehicles_used)})
        rows = [{"vehicle_id": r.vehicle_id, "dist_km": r.total_distance_km, "load": r.total_load, "stops": " -> ".join(str(s.stop_index) for s in r.stops)} for r in res.routes]
        detail_df = pd.DataFrame(rows)
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("2.6", "Volume 2", inp, "ortools-routing", res.status, res.vehicles_used > 0, {"total_distance_km": res.total_distance_km}, detail_df)

elif choice == "2.6b EV Fleet Range & CO2 Audit (Ch 6)":
    cust_df, cb = load_or_upload_csv("v2_6b_c", "vol02/veridia_ev_customers.csv", "EV Customers CSV")
    batt = st.sidebar.slider("Battery Capacity (kWh)", 40.0, 90.0, 55.0, 5.0)
    if st.button("Run Optimization", type="primary", key="run_v2_6b"):
        coords = list(zip(cust_df["x_km"], cust_df["y_km"], strict=True))
        n = len(coords)
        dist = [[int(round(1250.0 * math.hypot(coords[i][0] - coords[j][0], coords[i][1] - coords[j][1]))) for j in range(n)] for i in range(n)]
        tmat = [[int(round(d / 500.0)) for d in r] for r in dist]
        demands = [int(x) for x in cust_df["demand_pallets"]]
        tw = list(zip(cust_df["tw_start_min"].astype(int), cust_df["tw_end_min"].astype(int), strict=True))
        ev = solve_ev_vrptw(dist, tmat, demands, tw, [12, 12, 12, 12], battery_capacity_kwh=batt)
        st.session_state["res::v2_6b"] = (ev, cb)
    if "res::v2_6b" in st.session_state:
        ev, inp = st.session_state["res::v2_6b"]
        render_solver_status_banner(ev.status)
        render_scenario_comparison("v2_6b", {"EV Op Cost ($)": ev.ev_operating_cost_dollar, "Diesel Cost ($)": ev.diesel_baseline_cost_dollar, "CO2 Reduction (%)": ev.co2_reduction_pct})
        detail_df = pd.DataFrame([{"vehicle_id": r.vehicle_id, "dist_km": r.total_distance_km, "energy_kwh": r.energy_used_kwh, "final_soc_pct": r.final_soc_pct, "cost_dollar": r.operating_cost_dollar, "co2_kg": r.co2_kg} for r in ev.routes])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("2.6b", "Volume 2", inp, "ortools-ev-vrptw", ev.status, ev.vehicles_used > 0, {"co2_reduction_pct": ev.co2_reduction_pct}, detail_df)

elif choice == "2.7 Transit Frequency Setting (Ch 7)":
    lines_df, lb = load_or_upload_csv("v2_7_l", "vol02/veridia_transit_lines.csv", "Transit Lines CSV")
    max_fleet = st.sidebar.slider("Max Fleet Size (buses)", 30, 65, 45, 1)
    if st.button("Run Optimization", type="primary", key="run_v2_7"):
        res = solve_transit_frequencies(lines_df, max_fleet_size=max_fleet, solver_cfg=solver_cfg)
        st.session_state["res::v2_7"] = (res, lb)
    if "res::v2_7" in st.session_state:
        res, inp = st.session_state["res::v2_7"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v2_7", {"Fleet Used": float(res.total_fleet_used), "Wait Cost ($/h)": res.total_wait_cost_dollar_h, "Op Cost ($/h)": res.total_op_cost_dollar_h})
        detail_df = pd.DataFrame([p.model_dump() for p in res.plans])
        if not detail_df.empty:
            st.plotly_chart(px.bar(detail_df, x="line_id", y="headway_min", title="Optimal Clock-Face Headways (min)"), use_container_width=True)
        render_export_bar("2.7", "Volume 2", inp, solver_cfg.backend, res.status, res.status == "optimal", {"fleet_used": res.total_fleet_used}, detail_df)

elif choice == "2.7b Fleet Pareto & Sqrt Baseline (Ch 7)":
    lines_df, lb = load_or_upload_csv("v2_7b_l", "vol02/veridia_transit_lines.csv", "Transit Lines CSV")
    if st.button("Run Optimization", type="primary", key="run_v2_7b"):
        pareto = sweep_transit_fleet_pareto(lines_df, solver_cfg=solver_cfg)
        sqrt_b = square_root_frequency_baseline(lines_df)
        st.session_state["res::v2_7b"] = (pareto, sqrt_b, lb)
    if "res::v2_7b" in st.session_state:
        pareto, sqrt_b, inp = st.session_state["res::v2_7b"]
        render_solver_status_banner("optimal")
        render_scenario_comparison("v2_7b", {"Sqrt Fleet": float(sqrt_b.total_fleet_used), "Sqrt Wait ($/h)": sqrt_b.total_wait_cost_dollar_h, "Sqrt Op ($/h)": sqrt_b.total_op_cost_dollar_h})
        detail_df = pd.DataFrame([p.model_dump() for p in pareto])
        st.plotly_chart(px.line(detail_df, x="op_cost_dollar_h", y="wait_cost_dollar_h", text="fleet_used", markers=True, title="Fleet Operating Cost vs. Passenger Wait Cost Pareto ($/h)"), use_container_width=True)
        render_export_bar("2.7b", "Volume 2", inp, solver_cfg.backend, "optimal", True, {"sqrt_fleet": sqrt_b.total_fleet_used}, detail_df)

elif choice == "2.8 Crew Rostering CP-SAT (Ch 8)":
    duties_df, db = load_or_upload_csv("v2_8_d", "vol02/veridia_crew_duties.csv", "Crew Duties CSV")
    max_h = st.sidebar.slider("Max Paid Hours per Duty", 6.0, 10.0, 9.0, 0.5)
    if st.button("Run Optimization", type="primary", key="run_v2_8"):
        res = solve_crew_set_cover([f"P{i}" for i in range(1, 9)], duties_df, max_paid_hours_per_duty=max_h)
        st.session_state["res::v2_8"] = (res, db)
    if "res::v2_8" in st.session_state:
        res, inp = st.session_state["res::v2_8"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v2_8", {"Total Cost ($)": res.total_cost_dollar, "Duties Selected": float(res.duties_selected), "Paid Hours": res.total_paid_hours})
        detail_df = pd.DataFrame([{"duty_id": d} for d in res.selected_duty_ids])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("2.8", "Volume 2", inp, "ortools-cpsat", res.status, res.duties_selected > 0, {"total_cost_dollar": res.total_cost_dollar}, detail_df)

elif choice == "2.8b Vehicle Blocking + Crew Cover (Ch 8)":
    trips_df, tb = load_or_upload_csv("v2_8b_t", "vol02/veridia_trips_timetable.csv", "Trips CSV")
    duties_df, db = load_or_upload_csv("v2_8b_d", "vol02/veridia_crew_duties.csv", "Duties CSV")
    if st.button("Run Optimization", type="primary", key="run_v2_8b"):
        dh = {("Midtown", "Southport"): 15, ("Southport", "Harbor"): 12, ("Harbor", "Southport"): 12, ("Harbor", "Midtown"): 14}
        res = solve_vehicle_blocking_and_crew(trips_df, dh, [f"P{i}" for i in range(1, 9)], duties_df, max_paid_hours_per_duty=9.0)
        st.session_state["res::v2_8b"] = (res, tb + db)
    if "res::v2_8b" in st.session_state:
        res, inp = st.session_state["res::v2_8b"]
        render_solver_status_banner(res.crew_result.status)
        render_scenario_comparison("v2_8b", {"Vehicles Needed": float(res.vehicles_required), "Deadhead (min)": float(res.total_deadhead_min), "Crew Cost ($)": res.crew_result.total_cost_dollar})
        detail_df = pd.DataFrame([{"block_id": b.block_id, "trips": " -> ".join(b.trip_ids), "revenue_min": b.total_revenue_min, "deadhead_min": b.total_deadhead_min} for b in res.blocks])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("2.8b", "Volume 2", inp, "scipy-cpsat", res.crew_result.status, True, {"vehicles_required": res.vehicles_required}, detail_df)

elif choice == "2.9 Corridor MR&R MILP (Ch 9)":
    segs_df, sb = load_or_upload_csv("v2_9_s", "vol02/veridia_mrr_segments.csv", "Segments CSV")
    tr_df, tb = load_or_upload_csv("v2_9_t", "vol02/mrr_treatments.csv", "Treatments CSV")
    budget = st.sidebar.slider("Annual Budget ($)", 400_000.0, 900_000.0, 550_000.0, 25_000.0)
    if st.button("Run Optimization", type="primary", key="run_v2_9"):
        res = solve_corridor_mrr(segs_df, tr_df, annual_budget_dollar=budget, horizon_years=8, solver_cfg=solver_cfg)
        st.session_state["res::v2_9"] = (res, sb + tb)
    if "res::v2_9" in st.session_state:
        res, inp = st.session_state["res::v2_9"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v2_9", {"Avg Final PCI": res.avg_final_pci, "Total Spend ($)": res.total_spend_dollar, "Mobilization ($)": res.total_mobilization_dollar})
        detail_df = pd.DataFrame([i.model_dump() for i in res.interventions]) if res.interventions else pd.DataFrame([{"note": "none"}])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("2.9", "Volume 2", inp, solver_cfg.backend, res.status, res.status == "optimal", {"avg_final_pci": res.avg_final_pci, "total_spend_dollar": res.total_spend_dollar}, detail_df)

elif choice == "2.9b Bundled vs Unbundled MR&R (Ch 9)":
    segs_df, sb = load_or_upload_csv("v2_9b_s", "vol02/veridia_mrr_segments.csv", "Segments CSV")
    tr_df, tb = load_or_upload_csv("v2_9b_t", "vol02/mrr_treatments.csv", "Treatments CSV")
    budget = st.sidebar.slider("Annual Budget ($)", 450_000.0, 850_000.0, 550_000.0, 50_000.0)
    if st.button("Run Optimization", type="primary", key="run_v2_9b"):
        comp = compare_bundled_vs_unbundled_mrr(segs_df, tr_df, annual_budget_dollar=budget, horizon_years=6, solver_cfg=solver_cfg)
        sweep = sweep_mrr_budget(segs_df, tr_df, budgets_dollar=(450_000.0, 550_000.0, 650_000.0), horizon_years=6, solver_cfg=solver_cfg)
        st.session_state["res::v2_9b"] = (comp, sweep, sb + tb)
    if "res::v2_9b" in st.session_state:
        comp, sweep, inp = st.session_state["res::v2_9b"]
        render_solver_status_banner(comp.bundled.status)
        render_scenario_comparison("v2_9b", {"Mob Savings ($)": comp.mobilization_savings_dollar, "Bundled PCI": comp.bundled.avg_final_pci, "Unbundled PCI": comp.unbundled.avg_final_pci})
        detail_df = pd.DataFrame([p.model_dump() for p in sweep])
        st.plotly_chart(px.line(detail_df, x="annual_budget_dollar", y="avg_final_pci", markers=True, title="Annual Budget ($) vs. Final Corridor PCI"), use_container_width=True)
        render_export_bar("2.9b", "Volume 2", inp, solver_cfg.backend, comp.bundled.status, True, {"mob_savings_dollar": comp.mobilization_savings_dollar}, detail_df)

elif choice == "2.10 Work-Zone Scheduler CP-SAT (Ch 10)":
    modes_df, mb = load_or_upload_csv("v2_10_m", "vol02/veridia_workzone_modes.csv", "Work-Zone Modes CSV")
    det_w = st.sidebar.slider("Detour Delay Weight", 0.0, 2.0, 1.0, 0.25)
    if st.button("Run Optimization", type="primary", key="run_v2_10"):
        res = solve_workzone_schedule(modes_df, [("WZ1", "WZ2"), ("WZ2", "WZ5")], horizon_slots=24, detour_weight=det_w)
        st.session_state["res::v2_10"] = (res, mb)
    if "res::v2_10" in st.session_state:
        res, inp = st.session_state["res::v2_10"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v2_10", {"Social Cost ($)": res.total_social_cost_dollar, "Direct Cost ($)": res.total_direct_cost_dollar, "Makespan (slots)": float(res.makespan_slots)})
        detail_df = pd.DataFrame([s.model_dump() for s in res.schedule])
        if not detail_df.empty:
            fig = px.bar(detail_df, base="start_slot", x=(detail_df["end_slot"] - detail_df["start_slot"]), y="project_id", color="mode", orientation="h", title="Work-Zone Closure Gantt (slots)")
            fig.update_layout(xaxis_title="Slot")
            st.plotly_chart(fig, use_container_width=True)
        render_export_bar("2.10", "Volume 2", inp, "ortools-cpsat", res.status, len(res.schedule) > 0, {"total_social_cost_dollar": res.total_social_cost_dollar}, detail_df)

elif choice == "2.10b Detour-Coupled Work-Zone Pareto (Ch 10)":
    links_df, lb = load_or_upload_csv("v2_10b_l", "vol02/veridia_road_links.csv", "Road Links CSV")
    od_df, ob = load_or_upload_csv("v2_10b_o", "vol02/veridia_od_matrix.csv", "OD Matrix CSV")
    modes_df, mb = load_or_upload_csv("v2_10b_m", "vol02/veridia_workzone_modes.csv", "Work-Zone Modes CSV")
    if st.button("Run Optimization", type="primary", key="run_v2_10b"):
        impacts, pareto = evaluate_workzone_rerouting_impact(links_df, od_df, modes_df, [("WZ1", "WZ2"), ("WZ2", "WZ5")])
        st.session_state["res::v2_10b"] = (impacts, pareto, lb + ob + mb)
    if "res::v2_10b" in st.session_state:
        impacts, pareto, inp = st.session_state["res::v2_10b"]
        render_solver_status_banner("OPTIMAL")
        detail_df = pd.DataFrame([p.model_dump() for p in pareto])
        st.plotly_chart(px.line(detail_df, x="total_direct_cost_dollar", y="total_detour_cost_dollar", text="detour_weight", markers=True, title="Direct Cost vs. User Detour Cost Pareto ($)"), use_container_width=True)
        render_export_bar("2.10b", "Volume 2", inp, "ue-cpsat", "OPTIMAL", True, {"impacts": len(impacts)}, detail_df)

elif choice == "2.11 Stochastic DRT Fleet (Ch 11)":
    scens_df, sb = load_or_upload_csv("v2_11_s", "vol02/veridia_drt_scenarios.csv", "DRT Scenarios CSV")
    if st.button("Run Optimization", type="primary", key="run_v2_11"):
        res = solve_stochastic_drt_fleet(scens_df, solver_cfg=solver_cfg)
        st.session_state["res::v2_11"] = (res, sb)
    if "res::v2_11" in st.session_state:
        res, inp = st.session_state["res::v2_11"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v2_11", {"Committed Fleet": res.total_fleet_committed, "Expected Cost ($)": res.expected_total_cost_dollar, "VSS Savings ($)": res.vss_savings_dollar})
        detail_df = pd.DataFrame([{"zone_id": k, "fleet": v} for k, v in res.zone_fleet.items()])
        st.plotly_chart(px.bar(detail_df, x="zone_id", y="fleet", title="Committed DRT Fleet by Zone"), use_container_width=True)
        render_export_bar("2.11", "Volume 2", inp, solver_cfg.backend, res.status, res.status == "optimal", {"vss_savings_dollar": res.vss_savings_dollar}, detail_df)

elif choice == "2.11b CVaR Risk-Averse DRT & EVPI (Ch 11)":
    scens_df, sb = load_or_upload_csv("v2_11b_s", "vol02/veridia_drt_scenarios.csv", "DRT Scenarios CSV")
    lam = st.sidebar.slider("Risk Weight (lambda)", 0.0, 1.0, 0.5, 0.1)
    if st.button("Run Optimization", type="primary", key="run_v2_11b"):
        res = solve_cvar_drt_fleet(scens_df, risk_weight_lambda=lam, solver_cfg=solver_cfg)
        frontier = sweep_drt_risk_frontier(scens_df, solver_cfg=solver_cfg)
        st.session_state["res::v2_11b"] = (res, frontier, sb)
    if "res::v2_11b" in st.session_state:
        res, frontier, inp = st.session_state["res::v2_11b"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v2_11b", {"Expected Cost ($)": res.expected_total_cost_dollar, "CVaR_80 Tail ($)": res.cvar_tail_cost_dollar, "EVPI ($)": res.evpi_dollar})
        detail_df = pd.DataFrame([{"lambda": f.risk_weight_lambda, "expected_cost": f.expected_total_cost_dollar, "cvar_cost": f.cvar_tail_cost_dollar, "fleet": f.total_fleet_committed} for f in frontier])
        st.plotly_chart(px.line(detail_df, x="expected_cost", y="cvar_cost", text="lambda", markers=True, title="Expected Cost vs. CVaR_80 Tail-Risk Frontier ($)"), use_container_width=True)
        render_export_bar("2.11b", "Volume 2", inp, solver_cfg.backend, res.status, res.status == "optimal", {"evpi_dollar": res.evpi_dollar}, detail_df)

elif choice == "2.12 Safe Ramp Metering Shield (Ch 12)":
    r1 = st.sidebar.slider("Raw Ramp 1 Rate (vph)", 200.0, 1200.0, 850.0, 25.0)
    r2 = st.sidebar.slider("Raw Ramp 2 Rate (vph)", 200.0, 1200.0, 900.0, 25.0)
    if st.button("Run Optimization", type="primary", key="run_v2_12"):
        res = project_safe_ramp_metering([r1, r2], [200.0, 200.0], [1000.0, 1000.0], 3800.0, 5000.0)
        st.session_state["res::v2_12"] = (res, json.dumps({"r": [r1, r2]}).encode("utf-8"))
    if "res::v2_12" in st.session_state:
        res, inp = st.session_state["res::v2_12"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v2_12", {"Total Inflow (vph)": res.total_inflow_vph, "Intervention Norm (vph)": res.intervention_norm_vph})
        detail_df = pd.DataFrame({"ramp": ["R1", "R2"], "raw_vph": res.raw_rates_vph, "safe_vph": res.safe_rates_vph})
        st.plotly_chart(px.bar(detail_df.melt(id_vars="ramp"), x="ramp", y="value", color="variable", barmode="group", title="Raw RL vs. Shielded Ramp Metering Rates"), use_container_width=True)
        render_export_bar("2.12", "Volume 2", inp, "scipy-SLSQP", res.status, True, {"was_modified": res.was_modified}, detail_df, safety_shield_intervened=res.was_modified)

elif choice == "2.12b Multi-Step Safe RL Corridor Episode (Ch 12)":
    ep_df, eb = load_or_upload_csv("v2_12b_e", "vol02/veridia_ramp_episode.csv", "Ramp Episode CSV")
    cap = st.sidebar.slider("Bottleneck Capacity (vph)", 4600.0, 5600.0, 5000.0, 100.0)
    if st.button("Run Optimization", type="primary", key="run_v2_12b"):
        res = simulate_shielded_corridor_episode(
            upstream_demand_vph=ep_df["upstream_vph"].tolist(),
            raw_rl_actions_vph=ep_df[["raw_r1_vph", "raw_r2_vph"]].values.tolist(),
            ramp_arrivals_vph=ep_df[["arr_r1_vph", "arr_r2_vph"]].values.tolist(),
            min_rates_vph=[200.0, 200.0],
            max_rates_vph=[1000.0, 1000.0],
            bottleneck_cap_vph=cap,
            max_ramp_queues_veh=(35.0, 35.0),
            time_labels=ep_df["time_label"].tolist(),
        )
        st.session_state["res::v2_12b"] = (res, eb)
    if "res::v2_12b" in st.session_state:
        res, inp = st.session_state["res::v2_12b"]
        render_solver_status_banner("optimal")
        render_scenario_comparison("v2_12b", {"Unshielded Violations": float(res.unshielded_capacity_violations), "Shielded Violations": float(res.shielded_capacity_violations), "Shield Triggers": float(res.shield_trigger_count)})
        detail_df = pd.DataFrame([{"time": r.time_label, "raw_inflow": r.raw_inflow_vph, "safe_inflow": r.safe_inflow_vph, "cap": cap} for r in res.records])
        st.plotly_chart(px.line(detail_df, x="time", y=["raw_inflow", "safe_inflow", "cap"], markers=True, title="90-Min Peak: Raw RL vs. QP-Shielded Mainline Inflow (vph)"), use_container_width=True)
        render_export_bar("2.12b", "Volume 2", inp, "scipy-SLSQP", "optimal", res.shielded_capacity_violations == 0, {"shield_triggers": res.shield_trigger_count}, detail_df, safety_shield_intervened=res.shield_trigger_count > 0)
