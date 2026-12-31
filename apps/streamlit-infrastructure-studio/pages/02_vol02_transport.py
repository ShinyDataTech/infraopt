"""Volume 2: Transportation & Mobility Optimization Studio."""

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
from infraopt.transport.recipes.corridor_mrr import solve_corridor_mrr  # noqa: E402
from infraopt.transport.recipes.crew_rostering import solve_crew_set_cover  # noqa: E402
from infraopt.transport.recipes.cvrptw import solve_cvrptw  # noqa: E402
from infraopt.transport.recipes.maxband import solve_maxband_corridor  # noqa: E402
from infraopt.transport.recipes.od_skim import validate_and_skim_od  # noqa: E402
from infraopt.transport.recipes.pricing_and_dndp import (  # noqa: E402
    compute_first_best_tolls,
    screen_capacity_upgrades,
)
from infraopt.transport.recipes.safe_ramp_metering import (  # noqa: E402
    project_safe_ramp_metering,
)
from infraopt.transport.recipes.signal_mpc import solve_intersection_mpc_step  # noqa: E402
from infraopt.transport.recipes.stochastic_drt import solve_stochastic_drt_fleet  # noqa: E402
from infraopt.transport.recipes.traffic_assignment import solve_traffic_assignment  # noqa: E402
from infraopt.transport.recipes.transit_frequency import solve_transit_frequencies  # noqa: E402
from infraopt.transport.recipes.workzone_scheduler import solve_workzone_schedule  # noqa: E402

st.set_page_config(page_title="Vol 2 · Transport", layout="wide")
st.title("Volume 2: Transportation & Mobility (`infraopt-transport`)")

solver_cfg = render_solver_config_sidebar("vol02")
recipes = [
    "2.1 OD Skim & Connectivity",
    "2.2 Static Assignment (UE vs SO)",
    "2.3 Tolls & Upgrade Screener",
    "2.4 MAXBAND Green Wave",
    "2.5 Adaptive Signal MPC",
    "2.6 Fleet CVRPTW (OR-Tools)",
    "2.7 Transit Frequency Setting",
    "2.8 Crew Rostering (CP-SAT)",
    "2.9 Corridor MR&R (MILP)",
    "2.10 Work-Zone Scheduler (CP-SAT)",
    "2.11 Stochastic DRT Fleet",
    "2.12 Safe Ramp Metering Shield",
]
choice = st.sidebar.selectbox("Select Recipe", recipes, key="vol02_recipe")

if choice == "2.1 OD Skim & Connectivity":
    links_df, lb = load_or_upload_csv("v2_1_l", "vol02/road_links.csv", "Road Links CSV")
    od_df, ob = load_or_upload_csv("v2_1_o", "vol02/od_matrix.csv", "OD Matrix CSV")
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

elif choice == "2.2 Static Assignment (UE vs SO)":
    links_df, lb = load_or_upload_csv("v2_2_l", "vol02/road_links.csv", "Road Links CSV")
    od_df, ob = load_or_upload_csv("v2_2_o", "vol02/od_matrix.csv", "OD Matrix CSV")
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

elif choice == "2.3 Tolls & Upgrade Screener":
    links_df, lb = load_or_upload_csv("v2_3_l", "vol02/road_links.csv", "Road Links CSV")
    od_df, ob = load_or_upload_csv("v2_3_o", "vol02/od_matrix.csv", "OD Matrix CSV")
    cands_df, cb = load_or_upload_csv("v2_3_c", "vol02/upgrade_candidates.csv", "Candidates CSV")
    vot = st.sidebar.slider("Value of Time (NZD/h)", 15.0, 60.0, 28.0, 1.0)
    if st.button("Run Optimization", type="primary", key="run_v2_3"):
        tolls = compute_first_best_tolls(links_df, od_df, vot_nzd_per_h=vot)
        upgs = screen_capacity_upgrades(links_df, od_df, cands_df, vot_nzd_per_h=vot)
        st.session_state["res::v2_3"] = (tolls, upgs, lb + ob + cb)
    if "res::v2_3" in st.session_state:
        tolls, upgs, inp = st.session_state["res::v2_3"]
        render_solver_status_banner("optimal")
        render_scenario_comparison("v2_3", {"Price of Anarchy": tolls.price_of_anarchy, "Annual Benefit (NZD)": tolls.annual_benefit_nzd})
        detail_df = pd.DataFrame([u.model_dump() for u in upgs])
        st.plotly_chart(px.bar(detail_df, x="link_id", y="bcr_proxy", title="Capacity Upgrade Screening (BCR Proxy)"), use_container_width=True)
        render_export_bar("2.3", "Volume 2", inp, "scipy-frank-wolfe", "optimal", True, {"annual_benefit_nzd": tolls.annual_benefit_nzd}, detail_df)

elif choice == "2.4 MAXBAND Green Wave":
    sigs_df, sb = load_or_upload_csv("v2_4_s", "vol02/signals.csv", "Signals CSV")
    cycle_s = st.sidebar.slider("Cycle Length (s)", 60.0, 120.0, 90.0, 5.0)
    speed_kmh = st.sidebar.slider("Design Speed (km/h)", 35.0, 70.0, 50.0, 5.0)
    if st.button("Run Optimization", type="primary", key="run_v2_4"):
        res = solve_maxband_corridor(sigs_df, cycle_length_s=cycle_s, design_speed_kmh=speed_kmh, solver_cfg=solver_cfg)
        st.session_state["res::v2_4"] = (res, sb)
    if "res::v2_4" in st.session_state:
        res, inp = st.session_state["res::v2_4"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v2_4", {"Outbound Band (s)": res.outbound_band_s, "Inbound Band (s)": res.inbound_band_s, "Efficiency (%)": res.bandwidth_efficiency_pct})
        # Simple Time-Space Diagram
        fig = go.Figure()
        for row in sigs_df.sort_values("distance_m").itertuples(index=False):
            off = res.offsets_s.get(str(row.signal_id), 0.0)
            green_s = cycle_s * (1.0 - float(row.red_fraction))
            fig.add_trace(go.Scatter(x=[off, off + green_s], y=[float(row.distance_m), float(row.distance_m)], mode="lines", line=dict(color="green", width=10), name=str(row.signal_id)))
        fig.update_layout(title="MAXBAND Arterial Time-Space Diagram", xaxis_title="Time (s)", yaxis_title="Distance (m)")
        st.plotly_chart(fig, use_container_width=True)
        detail_df = pd.DataFrame([{"signal_id": k, "offset_s": v} for k, v in res.offsets_s.items()])
        render_export_bar("2.4", "Volume 2", inp, solver_cfg.backend, res.status, res.status == "optimal", {"outbound_band_s": res.outbound_band_s, "efficiency_pct": res.bandwidth_efficiency_pct}, detail_df)

elif choice == "2.5 Adaptive Signal MPC":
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

elif choice == "2.6 Fleet CVRPTW (OR-Tools)":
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

elif choice == "2.7 Transit Frequency Setting":
    lines_df, lb = load_or_upload_csv("v2_7_l", "vol02/transit_lines.csv", "Transit Lines CSV")
    max_fleet = st.sidebar.slider("Max Fleet Size (buses)", 10, 45, 22, 1)
    if st.button("Run Optimization", type="primary", key="run_v2_7"):
        res = solve_transit_frequencies(lines_df, max_fleet_size=max_fleet, solver_cfg=solver_cfg)
        st.session_state["res::v2_7"] = (res, lb)
    if "res::v2_7" in st.session_state:
        res, inp = st.session_state["res::v2_7"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v2_7", {"Fleet Used": float(res.total_fleet_used), "Wait Cost (NZD/h)": res.total_wait_cost_nzd_h, "Op Cost (NZD/h)": res.total_op_cost_nzd_h})
        detail_df = pd.DataFrame([p.model_dump() for p in res.plans])
        if not detail_df.empty:
            st.plotly_chart(px.bar(detail_df, x="line_id", y="headway_min", title="Optimal Clock-Face Headways (min)"), use_container_width=True)
        render_export_bar("2.7", "Volume 2", inp, solver_cfg.backend, res.status, res.status == "optimal", {"fleet_used": res.total_fleet_used}, detail_df)

elif choice == "2.8 Crew Rostering (CP-SAT)":
    duties_df, db = load_or_upload_csv("v2_8_d", "vol02/crew_duties.csv", "Crew Duties CSV")
    if st.button("Run Optimization", type="primary", key="run_v2_8"):
        res = solve_crew_set_cover(["P1", "P2", "P3", "P4"], duties_df)
        st.session_state["res::v2_8"] = (res, db)
    if "res::v2_8" in st.session_state:
        res, inp = st.session_state["res::v2_8"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v2_8", {"Total Cost (NZD)": res.total_cost_nzd, "Duties Selected": float(res.duties_selected), "Paid Hours": res.total_paid_hours})
        detail_df = pd.DataFrame([{"duty_id": d} for d in res.selected_duty_ids])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("2.8", "Volume 2", inp, "ortools-cpsat", res.status, res.duties_selected > 0, {"total_cost_nzd": res.total_cost_nzd}, detail_df)

elif choice == "2.9 Corridor MR&R (MILP)":
    segs_df, sb = load_or_upload_csv("v2_9_s", "vol02/mrr_segments.csv", "Segments CSV")
    tr_df, tb = load_or_upload_csv("v2_9_t", "vol02/mrr_treatments.csv", "Treatments CSV")
    budget = st.sidebar.slider("Annual Budget (NZD)", 150_000.0, 600_000.0, 320_000.0, 20_000.0)
    if st.button("Run Optimization", type="primary", key="run_v2_9"):
        res = solve_corridor_mrr(segs_df, tr_df, annual_budget_nzd=budget, horizon_years=6, solver_cfg=solver_cfg)
        st.session_state["res::v2_9"] = (res, sb + tb)
    if "res::v2_9" in st.session_state:
        res, inp = st.session_state["res::v2_9"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v2_9", {"Avg Final PCI": res.avg_final_pci, "Total Spend (NZD)": res.total_spend_nzd, "Mobilization (NZD)": res.total_mobilization_nzd})
        detail_df = pd.DataFrame([i.model_dump() for i in res.interventions]) if res.interventions else pd.DataFrame([{"note": "none"}])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("2.9", "Volume 2", inp, solver_cfg.backend, res.status, res.status == "optimal", {"avg_final_pci": res.avg_final_pci, "total_spend_nzd": res.total_spend_nzd}, detail_df)

elif choice == "2.10 Work-Zone Scheduler (CP-SAT)":
    modes_df, mb = load_or_upload_csv("v2_10_m", "vol02/workzone_modes.csv", "Work-Zone Modes CSV")
    det_w = st.sidebar.slider("Detour Delay Weight", 0.0, 2.0, 1.0, 0.25)
    if st.button("Run Optimization", type="primary", key="run_v2_10"):
        res = solve_workzone_schedule(modes_df, [("WZ1", "WZ2")], horizon_slots=20, detour_weight=det_w)
        st.session_state["res::v2_10"] = (res, mb)
    if "res::v2_10" in st.session_state:
        res, inp = st.session_state["res::v2_10"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v2_10", {"Social Cost (NZD)": res.total_social_cost_nzd, "Direct Cost (NZD)": res.total_direct_cost_nzd, "Makespan (slots)": float(res.makespan_slots)})
        detail_df = pd.DataFrame([s.model_dump() for s in res.schedule])
        if not detail_df.empty:
            fig = px.bar(detail_df, base="start_slot", x=(detail_df["end_slot"] - detail_df["start_slot"]), y="project_id", color="mode", orientation="h", title="Work-Zone Closure Gantt (slots)")
            fig.update_layout(xaxis_title="Slot")
            st.plotly_chart(fig, use_container_width=True)
        render_export_bar("2.10", "Volume 2", inp, "ortools-cpsat", res.status, len(res.schedule) > 0, {"total_social_cost_nzd": res.total_social_cost_nzd}, detail_df)

elif choice == "2.11 Stochastic DRT Fleet":
    scens_df, sb = load_or_upload_csv("v2_11_s", "vol02/drt_scenarios.csv", "DRT Scenarios CSV")
    if st.button("Run Optimization", type="primary", key="run_v2_11"):
        res = solve_stochastic_drt_fleet(scens_df, solver_cfg=solver_cfg)
        st.session_state["res::v2_11"] = (res, sb)
    if "res::v2_11" in st.session_state:
        res, inp = st.session_state["res::v2_11"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v2_11", {"Committed Fleet": res.total_fleet_committed, "Expected Cost (NZD)": res.expected_total_cost_nzd, "VSS Savings (NZD)": res.vss_savings_nzd})
        detail_df = pd.DataFrame([{"zone_id": k, "fleet": v} for k, v in res.zone_fleet.items()])
        st.plotly_chart(px.bar(detail_df, x="zone_id", y="fleet", title="Committed DRT Fleet by Zone"), use_container_width=True)
        render_export_bar("2.11", "Volume 2", inp, solver_cfg.backend, res.status, res.status == "optimal", {"vss_savings_nzd": res.vss_savings_nzd}, detail_df)

elif choice == "2.12 Safe Ramp Metering Shield":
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
