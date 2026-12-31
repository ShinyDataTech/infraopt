"""Volume 1: Foundations, Core Solvers & Expanded Recipes (Chapters 1–14)."""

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
from components.sample_data import (  # noqa: E402
    load_bytes_cached,
    load_json_cached,
    load_or_upload_csv,
)
from components.scenario_compare import render_scenario_comparison  # noqa: E402
from components.ui_helpers import (  # noqa: E402
    render_solver_config_sidebar,
    render_solver_status_banner,
)
from infraopt.recipes.bellman_dp import (  # noqa: E402
    compare_mpc_under_forecast_error,
    solve_asset_renewal_dp,
)
from infraopt.recipes.blending import (  # noqa: E402
    solve_elastic_mix_blending,
    solve_mix_blending,
    sweep_carbon_abatement_curve,
)
from infraopt.recipes.capital_rationing import (  # noqa: E402
    budget_sweep_capital_rationing,
    greedy_baseline_capital_rationing,
    solve_capital_rationing,
)
from infraopt.recipes.conic_truss_socp import (  # noqa: E402
    demo_nonconvex_multistart,
    solve_convex_socp_pipe_network,
)
from infraopt.recipes.crew_dispatch_lp import solve_quarry_dispatch  # noqa: E402
from infraopt.recipes.facility_location import solve_facility_location  # noqa: E402
from infraopt.recipes.feasibility_audit import (  # noqa: E402
    audit_capital_rationing_solution,
    audit_mix_blending_solution,
    create_core_governance_manifest,
)
from infraopt.recipes.max_flow_shortest_path import (  # noqa: E402
    solve_max_flow_min_cut,
    solve_time_expanded_transfer,
)
from infraopt.recipes.network_flow import solve_min_cost_flow  # noqa: E402
from infraopt.recipes.pareto_nsga2 import (  # noqa: E402
    solve_cost_carbon_pareto,
    solve_epsilon_constraint_slab,
    solve_tri_objective_corridor_pareto,
)
from infraopt.recipes.pipe_sizing_nlp import solve_continuous_pipe_sizing  # noqa: E402
from infraopt.recipes.pwl_curve import (  # noqa: E402
    evaluate_pwl_approximation_error,
    solve_pwl_pump_schedule,
    solve_tiered_tariff_disjunctive,
)
from infraopt.recipes.safe_ai_shield import project_safe_action  # noqa: E402
from infraopt.recipes.scenario_runner import run_mix_blending_tornado  # noqa: E402
from infraopt.recipes.solver_benchmark import benchmark_modeling_apis  # noqa: E402
from infraopt.recipes.stochastic_sizing import (  # noqa: E402
    solve_cvar_stochastic_capacity,
    solve_stochastic_capacity,
)
from infraopt.recipes.storage_mpc import simulate_storage_mpc  # noqa: E402
from infraopt.recipes.surrogate_opt import run_surrogate_assisted_optimization  # noqa: E402
from infraopt.recipes.unit_commitment_milp import solve_pump_unit_commitment  # noqa: E402
from infraopt.schemas.network_audit import audit_directed_network  # noqa: E402
from infraopt.schemas.portfolio import PortfolioProblem  # noqa: E402
from infraopt.schemas.units import audit_matrix_conditioning, normalize_engineering_table  # noqa: E402

st.set_page_config(page_title="Vol 1 · Foundations", layout="wide")
st.title("Volume 1: Optimization Recipes in Python (`infraopt-core`)")
st.caption("Interactive companion workbench covering all 14 textbook chapters — strictly decoupled from solver engines.")

solver_cfg = render_solver_config_sidebar("vol01")
recipes = [
    "1.1 Capital Rationing & Greedy vs. MILP Sweep (Ch 1)",
    "2.1 Network Topology Audit (Ch 2)",
    "2.2 SI Unit Normalization & Conditioning Audit (Ch 2)",
    "3.2 Solver Ecosystem & Multi-API Benchmark (Ch 3)",
    "4.1 Mix Blending, Duals & Elastic Diagnostics (Ch 4)",
    "4.2 Multi-Quarry Aggregate Dispatch LP (Ch 4)",
    "5.1 Min-Cost Flow & Congestion Alerts (Ch 5)",
    "5.2 Max-Flow Resilience & Time-Expanded Transfer (Ch 5)",
    "6.1 Facility Location: Loose vs. Tight Cuts (Ch 6)",
    "6.2 Pump Unit Commitment MILP (Ch 6)",
    "7.1 PWL Pump Schedule (Ch 7)",
    "7.2 Tiered Tariff & Disjunctive Mode Switch (Ch 7)",
    "8.1 Continuous Pipe Sizing NLP (Ch 8)",
    "8.2 Convex SOCP & Non-Convex Multi-Start (Ch 8)",
    "9.1 Storage MPC & Forecast-Error Resilience (Ch 9)",
    "9.2 Backward Bellman DP Asset Renewal (Ch 9)",
    "10.1 Cost-Carbon Pareto: NSGA-II vs. Epsilon (Ch 10)",
    "10.2 Tri-Objective Corridor Pareto & TOPSIS (Ch 10)",
    "11.1–11.2 Stochastic, CVaR & Robust Sizing (Ch 11)",
    "12.1–12.2 Surrogate Optimization + Safe AI Shield (Ch 12)",
    "13.2 Scenario Matrix & Tornado Sensitivity (Ch 13)",
    "14.2 Feasibility Auditor & SHA-256 Governance (Ch 14)",
]
choice = st.sidebar.selectbox("Select Chapter Recipe", recipes, key="vol01_recipe")

if choice.startswith("1.1 "):
    use_expanded = st.sidebar.checkbox("Use VRIA 12-Project Expanded Portfolio", value=True)
    ds_name = "vol01/capital_portfolio_expanded.json" if use_expanded else "vol01/capital_portfolio.json"
    data = load_json_cached(ds_name)
    raw_bytes = load_bytes_cached(ds_name)
    mult = st.sidebar.slider("Budget Scale Multiplier", 0.70, 1.30, 1.00, 0.05)
    data_mod = {
        **data,
        "budgets": [{**b, "budget": float(b["budget"]) * mult} for b in data["budgets"]],
    }
    st.dataframe(pd.DataFrame(data["candidates"]), use_container_width=True, hide_index=True)
    if st.button("Run Optimization", type="primary", key="run_v1_1"):
        prob = PortfolioProblem(**data_mod)
        milp_res = solve_capital_rationing(prob, backend=solver_cfg.backend, time_limit_s=solver_cfg.time_limit_s)
        greedy_res = greedy_baseline_capital_rationing(prob)
        sweep = budget_sweep_capital_rationing(prob, [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3])
        st.session_state["res::v1_1"] = (milp_res, greedy_res, sweep, json.dumps(data_mod).encode("utf-8"))
    if "res::v1_1" in st.session_state:
        milp_res, greedy_res, sweep, inp = st.session_state["res::v1_1"]
        render_solver_status_banner(milp_res.status)
        render_scenario_comparison(
            "v1_1",
            {
                "MILP Value": milp_res.objective_value,
                "Greedy BCR Value": greedy_res.objective_value,
                "MILP Gain": milp_res.objective_value - greedy_res.objective_value,
                "Total Spend ($)": milp_res.total_cost,
            },
        )
        sweep_df = pd.DataFrame(sweep)
        fig = px.line(sweep_df, x="multiplier", y=["milp_value", "greedy_value"], markers=True, title="Budget Sweep: Exact MILP vs. Greedy BCR Ranking")
        st.plotly_chart(fig, use_container_width=True)
        detail_df = pd.DataFrame([{"selected_id": s} for s in milp_res.selected_ids])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("1.1", "Volume 1", inp, milp_res.solver_backend, milp_res.status, milp_res.status == "optimal", milp_res.model_dump(exclude={"selected_ids"}), detail_df)
    else:
        st.caption(f"Loaded `{ds_name}` ({len(raw_bytes)} bytes). Click **Run Optimization**.")

elif choice.startswith("2.1 "):
    nodes_df, nb = load_or_upload_csv("v1_2_n", "vol01/network_nodes.csv", "Nodes CSV (optional)")
    edges_df, eb = load_or_upload_csv("v1_2_e", "vol01/network_edges.csv", "Edges CSV (optional)")
    st.dataframe(edges_df, use_container_width=True, hide_index=True)
    if st.button("Run Optimization", type="primary", key="run_v1_2"):
        _, rep = audit_directed_network(nodes_df, edges_df)
        st.session_state["res::v1_2"] = (rep, nb + eb)
    if "res::v1_2" in st.session_state:
        rep, inp = st.session_state["res::v1_2"]
        render_solver_status_banner("ok" if rep.passed else "failed", label="Audit Status")
        render_scenario_comparison("v1_2", {"Nodes": float(rep.node_count), "Edges": float(rep.edge_count), "Components": float(rep.num_components)})
        for iss in rep.issues:
            st.warning(iss)
        detail_df = pd.DataFrame([{"issue": i} for i in rep.issues]) if rep.issues else pd.DataFrame([{"issue": "None"}])
        render_export_bar("2.1", "Volume 1", inp, "networkx/pandera", "ok" if rep.passed else "issues", rep.passed, {"passed": rep.passed, "net_balance": rep.net_demand_balance}, detail_df)

elif choice.startswith("2.2 "):
    raw_df, rb = load_or_upload_csv("v1_22", "vol01/raw_mixed_units_pipes.csv", "Mixed-Unit Pipes CSV (optional)")
    st.dataframe(raw_df, use_container_width=True, hide_index=True)
    if st.button("Run Optimization", type="primary", key="run_v1_22"):
        norm_res = normalize_engineering_table(
            raw_df,
            {
                "diameter": ("diameter_raw", "diameter_unit"),
                "flow": ("flow_raw", "flow_unit"),
                "pressure": ("pressure_raw", "pressure_unit"),
                "power": ("power_raw", "power_unit"),
                "length": ("length_raw", "length_unit"),
            },
        )
        cond_unscaled = audit_matrix_conditioning({"budget_dollar": [4.5e7, 1.8e8], "failure_prob": [2e-4, 8e-4], "diameter_m": [r["diameter_m"] for r in norm_res.normalized_records]})
        cond_scaled = audit_matrix_conditioning({"budget_Mdollar": [45.0, 180.0], "failure_bps": [2.0, 8.0], "diameter_m": [r["diameter_m"] for r in norm_res.normalized_records]})
        st.session_state["res::v1_22"] = (norm_res, cond_unscaled, cond_scaled, rb)
    if "res::v1_22" in st.session_state:
        norm_res, c_un, c_sc, inp = st.session_state["res::v1_22"]
        render_solver_status_banner("ok", label="SI Normalization")
        render_scenario_comparison("v1_22", {"Conversions": float(len(norm_res.conversions_applied)), "Unscaled Ratio": c_un.dynamic_range_ratio, "Scaled Ratio": c_sc.dynamic_range_ratio})
        detail_df = pd.DataFrame(norm_res.normalized_records)
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        with st.expander("Conversion Audit Log", expanded=False):
            for msg in norm_res.conversions_applied:
                st.write(f"- {msg}")
        render_export_bar("2.2", "Volume 1", inp, "units/conditioning", c_sc.status, True, {"unscaled_status": c_un.status, "scaled_status": c_sc.status}, detail_df)

elif choice.startswith("3.2 "):
    n_items = st.sidebar.slider("Number of Candidate Projects", 12, 60, 30, 6)
    budget_ratio = st.sidebar.slider("Budget Ratio", 0.30, 0.80, 0.55, 0.05)
    if st.button("Run Optimization", type="primary", key="run_v1_32"):
        res = benchmark_modeling_apis(n_items=n_items, budget_ratio=budget_ratio, seed=42)
        st.session_state["res::v1_32"] = (res, f"{n_items}:{budget_ratio}".encode())
    if "res::v1_32" in st.session_state:
        res, inp = st.session_state["res::v1_32"]
        render_solver_status_banner("optimal" if res.all_objectives_match else "mismatch", label="Cross-Solver Parity")
        render_scenario_comparison("v1_32", {"Reference Objective": res.reference_objective, "Budget": res.budget, "APIs Tested": float(len(res.entries))})
        detail_df = pd.DataFrame([e.model_dump() for e in res.entries])
        st.plotly_chart(px.bar(detail_df, x="modeling_api", y=["build_time_ms", "solve_time_ms"], barmode="stack", title="Build vs. Solve Time Across Modeling APIs (ms)"), use_container_width=True)
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("3.2", "Volume 1", inp, "multi-api", "optimal", res.all_objectives_match, {"all_match": str(res.all_objectives_match), "ref_obj": res.reference_objective}, detail_df)

elif choice.startswith("4.1 "):
    mats_df, mb = load_or_upload_csv("v1_4_m", "vol01/mix_materials.csv", "Materials CSV (optional)")
    specs_df, sb = load_or_upload_csv("v1_4_s", "vol01/mix_specs.csv", "Specs CSV (optional)")
    max_carb = st.sidebar.slider("Max Carbon (kgCO2e/m3)", 60.0, 350.0, 220.0, 5.0)
    if st.button("Run Optimization", type="primary", key="run_v1_4"):
        res = solve_mix_blending(mats_df, specs_df, max_carbon_kg_m3=max_carb, solver_cfg=solver_cfg)
        diag = solve_elastic_mix_blending(mats_df, specs_df, max_carbon_kg_m3=max_carb, solver_cfg=solver_cfg) if res.status.lower() != "optimal" else None
        sweep = sweep_carbon_abatement_curve(mats_df, specs_df, [160.0, 180.0, 200.0, 220.0, 240.0, 260.0, 280.0], solver_cfg=solver_cfg)
        st.session_state["res::v1_4"] = (res, diag, sweep, mb + sb)
    if "res::v1_4" in st.session_state:
        res, diag, sweep, inp = st.session_state["res::v1_4"]
        render_solver_status_banner(res.status)
        if res.status.lower() == "optimal":
            mac = -res.carbon_shadow_price * 1000.0 if res.carbon_shadow_price is not None else 0.0
            render_scenario_comparison("v1_4", {"Cost ($/m3)": res.cost_per_m3, "Carbon (kgCO2e/m3)": res.carbon_per_m3, "MAC ($/tCO2e)": mac})
            detail_df = pd.DataFrame([{"material_id": k, "mass_kg_m3": v} for k, v in res.mix_kg_m3.items()])
            st.plotly_chart(px.bar(detail_df, x="material_id", y="mass_kg_m3", title="Optimal Mix Proportions (kg/m3)"), use_container_width=True)
            st.write("Binding constraints:", ", ".join(res.binding_constraints) or "None")
        else:
            st.warning(f"Infeasible cap! Elastic diagnostic: min achievable carbon = **{diag.min_achievable_carbon_kg_m3:.1f} kgCO2e/m3** (violation: {diag.min_carbon_violation_kg_m3:.1f}).")
            detail_df = pd.DataFrame([{"material_id": k, "suggested_kg_m3": v} for k, v in diag.suggested_mix_kg_m3.items()])
            st.dataframe(detail_df, use_container_width=True, hide_index=True)
        sw_df = pd.DataFrame([r for r in sweep if r["status"].lower() == "optimal"])
        if not sw_df.empty:
            st.plotly_chart(px.line(sw_df, x="carbon_cap_kg_m3", y="cost_per_m3", markers=True, title="Carbon Cap vs. Mix Cost Frontier"), use_container_width=True)
        render_export_bar("4.1", "Volume 1", inp, solver_cfg.backend, res.status, res.status == "optimal", {"cost_per_m3": res.cost_per_m3, "carbon_per_m3": res.carbon_per_m3, "shadow_price": str(res.carbon_shadow_price)}, detail_df)

elif choice.startswith("4.2 "):
    q_df, qb = load_or_upload_csv("v1_42_q", "vol01/quarry_supply.csv", "Quarries CSV (optional)")
    s_df, sb = load_or_upload_csv("v1_42_s", "vol01/project_demands.csv", "Sites CSV (optional)")
    h_df, hb = load_or_upload_csv("v1_42_h", "vol01/quarry_haul_costs.csv", "Haul Costs CSV (optional)")
    cap_mult = st.sidebar.slider("Quarry Capacity Multiplier", 0.90, 1.50, 1.00, 0.05)
    q_mod = q_df.copy()
    q_mod["capacity_t"] = q_mod["capacity_t"] * cap_mult
    if st.button("Run Optimization", type="primary", key="run_v1_42"):
        res = solve_quarry_dispatch(q_mod, s_df, h_df, solver_cfg=solver_cfg)
        st.session_state["res::v1_42"] = (res, qb + sb + hb)
    if "res::v1_42" in st.session_state:
        res, inp = st.session_state["res::v1_42"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v1_42", {"Total Cost ($)": res.total_cost_dollar, "Total Carbon (kg)": res.total_carbon_kg})
        detail_df = pd.DataFrame(res.shipments)
        if not detail_df.empty:
            st.plotly_chart(px.bar(detail_df, x="site_id", y="tonnes", color="quarry_id", title="Optimal Quarry-to-Site Aggregate Allocation (t)"), use_container_width=True)
        dual_df = pd.DataFrame([{"quarry_id": k, "shadow_price_dollar_t": v} for k, v in res.quarry_shadow_prices_dollar_t.items()])
        st.dataframe(dual_df, use_container_width=True, hide_index=True)
        render_export_bar("4.2", "Volume 1", inp, solver_cfg.backend, res.status, res.status == "optimal", {"total_cost_dollar": res.total_cost_dollar, "total_carbon_kg": res.total_carbon_kg}, detail_df)

elif choice.startswith("5.1 "):
    nodes_df, nb = load_or_upload_csv("v1_5_n", "vol01/network_nodes.csv", "Nodes CSV (optional)")
    edges_df, eb = load_or_upload_csv("v1_5_e", "vol01/network_edges.csv", "Edges CSV (optional)")
    util_thr = st.sidebar.slider("Congestion Alert Threshold", 0.5, 1.0, 0.9, 0.05)
    if st.button("Run Optimization", type="primary", key="run_v1_5"):
        res = solve_min_cost_flow(nodes_df, edges_df, utilization_alert=util_thr, solver_cfg=solver_cfg)
        st.session_state["res::v1_5"] = (res, nb + eb)
    if "res::v1_5" in st.session_state:
        res, inp = st.session_state["res::v1_5"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v1_5", {"Total Cost": res.total_cost, "Max Utilization (%)": res.max_utilization_pct})
        detail_df = pd.DataFrame([{"edge_id": k, "flow": v} for k, v in res.edge_flows.items()])
        st.plotly_chart(px.bar(detail_df, x="edge_id", y="flow", title="Optimal Directed Edge Flows"), use_container_width=True)
        render_export_bar("5.1", "Volume 1", inp, solver_cfg.backend, res.status, res.status == "optimal", {"total_cost": res.total_cost, "max_util_pct": res.max_utilization_pct}, detail_df)

elif choice.startswith("5.2 "):
    e_df, eb = load_or_upload_csv("v1_52_e", "vol01/water_corridor_network.csv", "Corridor Network CSV (optional)")
    t_df, tb = load_or_upload_csv("v1_52_t", "vol01/time_expanded_transfers.csv", "Transfers CSV (optional)")
    init_s = st.sidebar.slider("Initial Reservoir Storage (ML)", 15.0, 100.0, 40.0, 5.0)
    if st.button("Run Optimization", type="primary", key="run_v1_52"):
        mf = solve_max_flow_min_cut(e_df, "SRC", "SNK")
        te = solve_time_expanded_transfer(t_df, initial_storage_ml=init_s, solver_cfg=solver_cfg)
        st.session_state["res::v1_52"] = (mf, te, eb + tb)
    if "res::v1_52" in st.session_state:
        mf, te, inp = st.session_state["res::v1_52"]
        render_solver_status_banner(te.status)
        render_scenario_comparison("v1_52", {"Max Corridor Flow (ML/d)": mf.max_flow, "Min-Cut Links": float(len(mf.min_cut_edges)), "Transfer Cost ($)": te.total_cost_dollar})
        out_df = pd.DataFrame(mf.outage_impacts)
        st.plotly_chart(px.bar(out_df, x="edge_id", y="pct_loss", title="N-1 Single-Link Outage Capacity Loss (%)"), use_container_width=True)
        st.caption(f"Critical Min-Cut Edges: `{', '.join(mf.min_cut_edges)}`")
        te_df = pd.DataFrame({"period": list(range(1, len(te.transfer_ml) + 1)), "transfer_ml": te.transfer_ml, "end_storage_ml": te.storage_ml[1:]})
        st.plotly_chart(px.bar(te_df, x="period", y=["transfer_ml", "end_storage_ml"], barmode="group", title="Time-Expanded Transfer & Storage Trajectory"), use_container_width=True)
        render_export_bar("5.2", "Volume 1", inp, solver_cfg.backend, te.status, te.status == "optimal", {"max_flow": mf.max_flow, "transfer_cost": te.total_cost_dollar}, out_df)

elif choice.startswith("6.1 "):
    use_cuts = st.sidebar.checkbox("Enable Disaggregate Tight Cuts", value=True)
    dem_mult = st.sidebar.slider("Demand Multiplier", 0.6, 1.5, 1.0, 0.1)
    facs = pd.DataFrame([{"facility_id": "F1", "fixed_cost": 500.0, "capacity": 100.0}, {"facility_id": "F2", "fixed_cost": 420.0, "capacity": 100.0}, {"facility_id": "F3", "fixed_cost": 650.0, "capacity": 150.0}])
    dems = pd.DataFrame([{"zone_id": "Z1", "demand": 50.0 * dem_mult}, {"zone_id": "Z2", "demand": 60.0 * dem_mult}])
    costs = pd.DataFrame([{"facility_id": f, "zone_id": z, "unit_cost": c} for (f, z, c) in [("F1", "Z1", 2.0), ("F1", "Z2", 7.0), ("F2", "Z1", 6.0), ("F2", "Z2", 2.0), ("F3", "Z1", 3.0), ("F3", "Z2", 3.0)]])
    if st.button("Run Optimization", type="primary", key="run_v1_6"):
        res = solve_facility_location(facs, dems, costs, use_tight_cuts=use_cuts, solver_cfg=solver_cfg)
        st.session_state["res::v1_6"] = (res, dems.to_csv(index=False).encode("utf-8"))
    if "res::v1_6" in st.session_state:
        res, inp = st.session_state["res::v1_6"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v1_6", {"Total Cost": res.total_cost, "Fixed Cost": res.fixed_cost, "Transport Cost": res.transport_cost})
        detail_df = pd.DataFrame(res.allocations) if res.allocations else pd.DataFrame([{"note": "none"}])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("6.1", "Volume 1", inp, solver_cfg.backend, res.status, res.status == "optimal", {"total_cost": res.total_cost, "opened": ",".join(res.opened_facilities)}, detail_df)

elif choice.startswith("6.2 "):
    u_df, ub = load_or_upload_csv("v1_62", "vol01/pump_units_schedule.csv", "Pump Units CSV (optional)")
    use_sym = st.sidebar.checkbox("Enable Symmetry Breaking", value=True)
    use_tight = st.sidebar.checkbox("Enable Tight Big-M Bounds", value=True)
    dem = [55.0, 65.0, 95.0, 140.0, 185.0, 210.0, 195.0, 160.0, 130.0, 105.0, 80.0, 60.0]
    tar = [0.09, 0.08, 0.11, 0.18, 0.28, 0.38, 0.42, 0.35, 0.26, 0.19, 0.13, 0.10]
    if st.button("Run Optimization", type="primary", key="run_v1_62"):
        res = solve_pump_unit_commitment(u_df, dem, tar, use_symmetry_breaking=use_sym, use_tight_big_m=use_tight, solver_cfg=solver_cfg)
        st.session_state["res::v1_62"] = (res, ub)
    if "res::v1_62" in st.session_state:
        res, inp = st.session_state["res::v1_62"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v1_62", {"Total Cost ($)": res.total_cost_dollar, "LP Bound": res.lp_relaxation_bound, "Integrality Gap (%)": res.integrality_gap_pct, "Solve (ms)": res.solve_time_ms})
        rows = [{"unit_id": u, "hour": h, "flow_m3h": q} for u, qs in res.unit_flow_m3h.items() for h, q in enumerate(qs)]
        detail_df = pd.DataFrame(rows)
        st.plotly_chart(px.bar(detail_df, x="hour", y="flow_m3h", color="unit_id", title="Optimal Parallel Pump Unit Commitment Schedule"), use_container_width=True)
        render_export_bar("6.2", "Volume 1", inp, solver_cfg.backend, res.status, res.status == "optimal", {"total_cost_dollar": res.total_cost_dollar, "lp_bound": res.lp_relaxation_bound}, detail_df)

elif choice.startswith("7.1 "):
    bp_df, bb = load_or_upload_csv("v1_7_bp", "vol01/pump_breakpoints.csv", "Pump Curve CSV (optional)")
    target_vol = st.sidebar.slider("Daily Target Volume (m3)", 200.0, 1200.0, 680.0, 40.0)
    tariffs = [0.10, 0.09, 0.08, 0.10, 0.15, 0.25, 0.35, 0.38, 0.30, 0.22, 0.14, 0.10]
    if st.button("Run Optimization", type="primary", key="run_v1_7"):
        res = solve_pwl_pump_schedule(bp_df, tariffs, target_volume_m3=target_vol, solver_cfg=solver_cfg)
        st.session_state["res::v1_7"] = (res, bb)
    if "res::v1_7" in st.session_state:
        res, inp = st.session_state["res::v1_7"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v1_7", {"Energy Cost ($)": res.total_energy_cost, "Volume (m3)": res.total_volume_m3})
        detail_df = pd.DataFrame({"hour": list(range(len(res.hourly_flow_m3h))), "flow_m3h": res.hourly_flow_m3h, "power_kw": res.hourly_power_kw, "tariff": tariffs[: len(res.hourly_flow_m3h)]})
        st.plotly_chart(px.bar(detail_df, x="hour", y="flow_m3h", title="Optimal PWL Pump Schedule"), use_container_width=True)
        render_export_bar("7.1", "Volume 1", inp, solver_cfg.backend, res.status, res.status == "optimal", {"cost_dollar": res.total_energy_cost, "volume_m3": res.total_volume_m3}, detail_df)

elif choice.startswith("7.2 "):
    t_df, tb = load_or_upload_csv("v1_72", "vol01/tiered_tariff_blocks.csv", "Tiered Tariff CSV (optional)")
    standby = st.sidebar.slider("Standby Cost per Active Hour ($)", 5.0, 50.0, 15.0, 5.0)
    demands = [0.0, 15.0, 45.0, 75.0, 105.0, 145.0, 130.0, 88.0, 52.0, 0.0]
    if st.button("Run Optimization", type="primary", key="run_v1_72"):
        res = solve_tiered_tariff_disjunctive(t_df, demands, standby_cost_dollar=standby, solver_cfg=solver_cfg)
        errs = evaluate_pwl_approximation_error([3, 5, 9, 17])
        st.session_state["res::v1_72"] = (res, errs, tb)
    if "res::v1_72" in st.session_state:
        res, errs, inp = st.session_state["res::v1_72"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v1_72", {"Total Cost ($)": res.total_cost_dollar, "Energy Cost": res.energy_cost_dollar, "Standby Cost": res.standby_cost_dollar})
        rows = []
        for h in range(len(res.hourly_flow_m3h)):
            row = {"hour": h, "mode": res.hourly_mode[h], "flow_m3h": res.hourly_flow_m3h[h]}
            for tk, vals in res.tier_allocations_m3h.items():
                row[tk] = vals[h]
            rows.append(row)
        detail_df = pd.DataFrame(rows)
        st.plotly_chart(px.bar(detail_df, x="hour", y=list(res.tier_allocations_m3h.keys()), title="Tiered Tariff Block Allocations (m3/h)"), use_container_width=True)
        err_df = pd.DataFrame(errs)
        st.plotly_chart(px.line(err_df, x="n_breakpoints", y=["max_error_kw", "rmse_kw"], markers=True, title="PWL Approximation Error vs. Breakpoint Count"), use_container_width=True)
        render_export_bar("7.2", "Volume 1", inp, solver_cfg.backend, res.status, res.status == "optimal", {"total_cost_dollar": res.total_cost_dollar}, detail_df)

elif choice.startswith("8.1 "):
    pipes_df, pb = load_or_upload_csv("v1_8_p", "vol01/pipes.csv", "Pipes CSV (optional)")
    max_v = st.sidebar.slider("Max Velocity (m/s)", 1.0, 3.5, 2.5, 0.1)
    if st.button("Run Optimization", type="primary", key="run_v1_8"):
        res = solve_continuous_pipe_sizing(pipes_df, max_velocity_ms=max_v)
        st.session_state["res::v1_8"] = (res, pb)
    if "res::v1_8" in st.session_state:
        res, inp = st.session_state["res::v1_8"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v1_8", {"Total Annual Cost": res.total_annual_cost, "CapEx": res.capex_annual, "OpEx": res.opex_annual})
        detail_df = pd.DataFrame([{"pipe_id": k, "diameter_m": v, "velocity_ms": res.velocities_ms.get(k, 0.0)} for k, v in res.diameters_m.items()])
        st.plotly_chart(px.bar(detail_df, x="pipe_id", y="diameter_m", title="Optimal Continuous Diameters (m)"), use_container_width=True)
        render_export_bar("8.1", "Volume 1", inp, "scipy-L-BFGS-B", res.status, res.status == "optimal", {"total_annual_cost": res.total_annual_cost}, detail_df)

elif choice.startswith("8.2 "):
    p_df, pb = load_or_upload_csv("v1_82", "vol01/reservoir_network_nlp.csv", "Trunk Main CSV (optional)")
    n_starts = st.sidebar.slider("Non-Convex Multi-Start Runs", 4, 24, 12, 2)
    if st.button("Run Optimization", type="primary", key="run_v1_82"):
        socp = solve_convex_socp_pipe_network(p_df)
        ms = demo_nonconvex_multistart(n_starts=n_starts, seed=42)
        st.session_state["res::v1_82"] = (socp, ms, pb)
    if "res::v1_82" in st.session_state:
        socp, ms, inp = st.session_state["res::v1_82"]
        render_solver_status_banner(socp.status)
        render_scenario_comparison("v1_82", {"Convex Cost ($/yr)": socp.total_annual_cost, "DCP Verified": 1.0 if socp.is_dcp else 0.0, "Distinct Local Optima": float(ms.n_distinct_optima)})
        detail_df = pd.DataFrame([{"pipe_id": k, "diameter_m": v, "velocity_ms": socp.velocities_ms[k], "head_loss_m": socp.head_loss_m[k]} for k, v in socp.diameters_m.items()])
        st.plotly_chart(px.bar(detail_df, x="pipe_id", y="diameter_m", title=f"Convex CVXPY ({socp.solver_used}) Global-Optimal Trunk Diameters"), use_container_width=True)
        ms_df = pd.DataFrame(ms.runs)
        st.plotly_chart(px.scatter(ms_df, x="x_opt", y="cost", color="is_global_best", title="Non-Convex Multi-Start Convergence Points"), use_container_width=True)
        render_export_bar("8.2", "Volume 1", inp, f"cvxpy-{socp.solver_used}", socp.status, socp.is_dcp, {"total_annual_cost": socp.total_annual_cost, "dcp": str(socp.is_dcp)}, detail_df)

elif choice.startswith("9.1 "):
    df48, db = load_or_upload_csv("v1_9", "vol01/storage_tariff_48h.csv", "48h Tariff CSV (optional)")
    horizon = st.sidebar.slider("MPC Horizon (h)", 4, 24, 12, 2)
    noise_pct = st.sidebar.slider("Max Forecast Noise (%)", 0, 40, 20, 5)
    prices = df48["price_dollar_kwh"].tolist()
    loads = df48["load_kw"].tolist()
    if st.button("Run Optimization", type="primary", key="run_v1_9"):
        res = simulate_storage_mpc(soc_init_kwh=60.0, prices=prices, loads_kw=loads, horizon=horizon)
        cmp_res = compare_mpc_under_forecast_error(60.0, prices, loads, [0.0, 0.10, noise_pct / 100.0], horizon=horizon)
        st.session_state["res::v1_9"] = (res, cmp_res, db)
    if "res::v1_9" in st.session_state:
        res, cmp_res, inp = st.session_state["res::v1_9"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v1_9", {"Total Cost ($)": res.total_cost_dollar, "Perfect Foresight": cmp_res.perfect_foresight_cost, "Max SoC (kWh)": max(res.soc_trajectory_kwh)})
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Charge (kW)", y=res.charge_kw))
        fig.add_trace(go.Bar(name="Discharge (kW)", y=[-v for v in res.discharge_kw]))
        fig.add_trace(go.Scatter(name="SoC (kWh)", y=res.soc_trajectory_kwh[:-1], yaxis="y2"))
        fig.update_layout(title="48h Storage MPC Dispatch & SoC", yaxis2=dict(title="SoC (kWh)", overlaying="y", side="right"))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(pd.DataFrame(cmp_res.rows), use_container_width=True, hide_index=True)
        detail_df = pd.DataFrame({"hour": list(range(len(res.charge_kw))), "charge_kw": res.charge_kw, "discharge_kw": res.discharge_kw, "soc_kwh": res.soc_trajectory_kwh[:-1]})
        render_export_bar("9.1", "Volume 1", inp, "scipy-highs", res.status, res.status == "optimal", {"total_cost_dollar": res.total_cost_dollar}, detail_df)

elif choice.startswith("9.2 "):
    s_df, sb = load_or_upload_csv("v1_92", "vol01/dp_asset_renewal_states.csv", "DP States CSV (optional)")
    horizon = st.sidebar.slider("Planning Horizon (yr)", 5, 15, 10, 1)
    disc = st.sidebar.slider("Discount Rate (%)", 1.0, 10.0, 5.0, 0.5) / 100.0
    if st.button("Run Optimization", type="primary", key="run_v1_92"):
        dp = solve_asset_renewal_dp(s_df, horizon_years=horizon, discount_rate=disc, start_state=2)
        st.session_state["res::v1_92"] = (dp, sb)
    if "res::v1_92" in st.session_state:
        dp, inp = st.session_state["res::v1_92"]
        render_solver_status_banner("optimal")
        render_scenario_comparison("v1_92", {"Optimal PV Cost ($)": dp.simulated_total_pv_cost, "Horizon (yr)": float(dp.horizon_years)})
        pol_df = pd.DataFrame(dp.policy_table, index=[f"Y{t+1}" for t in range(dp.horizon_years)]).T
        st.dataframe(pol_df, use_container_width=True)
        detail_df = pd.DataFrame({"year": list(range(1, dp.horizon_years + 1)), "start_state": dp.simulated_states[:-1], "action": dp.simulated_actions, "end_state": dp.simulated_states[1:]})
        render_export_bar("9.2", "Volume 1", inp, "bellman-dp", "optimal", True, {"pv_cost_dollar": dp.simulated_total_pv_cost}, detail_df)

elif choice.startswith("10.1 "):
    pop_size = st.sidebar.slider("Population Size", 30, 120, 60, 10)
    n_gen = st.sidebar.slider("Generations", 20, 80, 40, 10)
    if st.button("Run Optimization", type="primary", key="run_v1_10"):
        res = solve_cost_carbon_pareto(pop_size=pop_size, n_gen=n_gen, seed=42)
        ep = solve_epsilon_constraint_slab(n_points=12)
        st.session_state["res::v1_10"] = (res, ep, f"{pop_size}:{n_gen}".encode())
    if "res::v1_10" in st.session_state:
        res, ep, inp = st.session_state["res::v1_10"]
        render_solver_status_banner("optimal_pareto" if res.pareto_count > 0 else "infeasible")
        detail_df = pd.DataFrame({"cost_dollar_m2": res.costs_dollar_m2, "carbon_kg_m2": res.carbon_kg_m2, "thickness_m": res.thickness_m, "scm_fraction": res.scm_fraction})
        fig = px.scatter(detail_df, x="cost_dollar_m2", y="carbon_kg_m2", hover_data=["thickness_m", "scm_fraction"], title="NSGA-II Frontier vs. Exact Epsilon-Constraint Benchmark")
        fig.add_scatter(x=ep.costs_dollar_m2, y=ep.carbon_kg_m2, mode="lines+markers", name="Exact Epsilon-Constraint", line=dict(color="#0D9488"))
        fig.add_scatter(x=[res.costs_dollar_m2[res.knee_index]], y=[res.carbon_kg_m2[res.knee_index]], mode="markers", marker=dict(size=14, color="gold", symbol="star"), name="Knee Point")
        st.plotly_chart(fig, use_container_width=True)
        render_export_bar("10.1", "Volume 1", inp, "pymoo-NSGA2+SLSQP", "optimal_pareto", res.pareto_count > 0, {"pareto_count": res.pareto_count, "knee_index": res.knee_index}, detail_df)

elif choice.startswith("10.2 "):
    w_cost = st.sidebar.slider("Weight: Cost", 0.0, 1.0, 0.4, 0.05)
    w_carb = st.sidebar.slider("Weight: Carbon", 0.0, 1.0, 0.3, 0.05)
    w_res = st.sidebar.slider("Weight: Resilience", 0.0, 1.0, 0.3, 0.05)
    if st.button("Run Optimization", type="primary", key="run_v1_102"):
        tri = solve_tri_objective_corridor_pareto(pop_size=60, n_gen=35, weights=(w_cost, w_carb, w_res), seed=42)
        st.session_state["res::v1_102"] = (tri, f"{w_cost}:{w_carb}:{w_res}".encode())
    if "res::v1_102" in st.session_state:
        tri, inp = st.session_state["res::v1_102"]
        render_solver_status_banner("optimal_pareto")
        idx = tri.topsis_index
        render_scenario_comparison("v1_102", {"TOPSIS Cost ($k/km)": tri.costs_kdollar_km[idx], "TOPSIS Carbon (t/km)": tri.carbon_t_km[idx], "TOPSIS Resilience": tri.resilience_score[idx]})
        detail_df = pd.DataFrame({"cost_kdollar_km": tri.costs_kdollar_km, "carbon_t_km": tri.carbon_t_km, "resilience": tri.resilience_score, "topsis_score": tri.topsis_scores})
        st.plotly_chart(px.scatter(detail_df, x="cost_kdollar_km", y="carbon_t_km", color="resilience", size="topsis_score", title="Tri-Objective Corridor Retrofit Frontier"), use_container_width=True)
        render_export_bar("10.2", "Volume 1", inp, "pymoo-NSGA2-TOPSIS", "optimal_pareto", True, {"topsis_index": idx, "pareto_count": tri.pareto_count}, detail_df)

elif choice.startswith("11.1"):
    scen_df, sb = load_or_upload_csv("v1_11_sc", "vol01/stormwater_rainfall_scenarios.csv", "Scenarios CSV (optional)")
    penalty = st.sidebar.slider("Shortfall Penalty ($/ML)", 150.0, 1000.0, 450.0, 25.0)
    alpha = st.sidebar.slider("CVaR Confidence Level (alpha)", 0.70, 0.95, 0.90, 0.05)
    lam = st.sidebar.slider("Risk Aversion Weight (lambda)", 0.0, 1.0, 0.5, 0.1)
    if st.button("Run Optimization", type="primary", key="run_v1_11"):
        base_sc = scen_df.rename(columns={"demand_ml": "demand"}) if "demand_ml" in scen_df.columns else scen_df
        res_rn = solve_stochastic_capacity(base_sc, shortfall_penalty_per_unit=penalty, solver_cfg=solver_cfg)
        res_cv = solve_cvar_stochastic_capacity(scen_df, shortfall_penalty_per_unit=penalty, alpha=alpha, risk_weight=lam, solver_cfg=solver_cfg)
        st.session_state["res::v1_11"] = (res_rn, res_cv, sb)
    if "res::v1_11" in st.session_state:
        res_rn, res_cv, inp = st.session_state["res::v1_11"]
        render_solver_status_banner(res_cv.status)
        render_scenario_comparison("v1_11", {"CVaR-Opt Cap (ML)": res_cv.optimal_capacity, "Expected Cost": res_cv.expected_total_cost, f"CVaR-{int(alpha*100)}": res_cv.cvar_cost, "EVPI": res_cv.evpi})
        detail_df = scen_df.copy()
        detail_df["scenario_cost"] = res_cv.scenario_costs
        st.plotly_chart(px.bar(detail_df, x=detail_df.columns[0], y="scenario_cost", title="Scenario Cost Distribution under Optimal Risk-Aware Capacity"), use_container_width=True)
        render_export_bar("11.2", "Volume 1", inp, solver_cfg.backend, res_cv.status, res_cv.status == "optimal", res_cv.model_dump(exclude={"scenario_costs"}), detail_df)

elif choice.startswith("12.1"):
    n_infill = st.sidebar.slider("Surrogate Active Infill Steps", 2, 14, 8, 2)
    cap = st.sidebar.slider("Shield Max Total Sum Limit", 1.10, 1.80, 1.55, 0.05)
    if st.button("Run Optimization", type="primary", key="run_v1_12"):
        surr = run_surrogate_assisted_optimization(n_init=8, n_infill=n_infill, seed=42)
        shield = project_safe_action([surr.predicted_opt_x, 0.72], [0.65, 0.35], [0.88, 0.85], max_total_sum=cap)
        st.session_state["res::v1_12"] = (surr, shield, f"{n_infill}:{cap}".encode())
    if "res::v1_12" in st.session_state:
        surr, shield, inp = st.session_state["res::v1_12"]
        render_solver_status_banner(shield.status)
        render_scenario_comparison("v1_12", {"Predicted Opt x": surr.predicted_opt_x, "True Opt x": surr.true_opt_x, "Shield Intervention": shield.intervention_norm})
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=surr.grid_x, y=surr.true_grid_y, name="True Simulator", line=dict(dash="dash")))
        fig.add_trace(go.Scatter(x=surr.grid_x, y=surr.gp_mean, name="GPR Mean"))
        fig.add_trace(go.Scatter(x=surr.sample_x, y=surr.sample_y, mode="markers", name="Samples"))
        fig.update_layout(title="GPR Surrogate Model & Active Infill Samples")
        st.plotly_chart(fig, use_container_width=True)
        detail_df = pd.DataFrame({"actuator": ["Impeller Speed", "Valve Opening"], "raw_ai": shield.raw_action, "safe_shielded": shield.safe_action})
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("12.2", "Volume 1", inp, "sklearn-GPR+SLSQP", shield.status, True, {"was_modified": shield.was_modified, "intervention_norm": shield.intervention_norm}, detail_df, safety_shield_intervened=shield.was_modified)

elif choice.startswith("13.2 "):
    mats_df, mb = load_or_upload_csv("v1_13_m", "vol01/mix_materials.csv", "Materials CSV (optional)")
    specs_df, sb = load_or_upload_csv("v1_13_s", "vol01/mix_specs.csv", "Specs CSV (optional)")
    pert = st.sidebar.slider("Assumption Perturbation (±%)", 5, 30, 15, 5) / 100.0
    if st.button("Run Optimization", type="primary", key="run_v1_132"):
        torn = run_mix_blending_tornado(mats_df, specs_df, base_carbon_cap=220.0, perturbation_pct=pert, solver_cfg=solver_cfg)
        st.session_state["res::v1_132"] = (torn, mb + sb)
    if "res::v1_132" in st.session_state:
        torn, inp = st.session_state["res::v1_132"]
        render_solver_status_banner("optimal")
        render_scenario_comparison("v1_132", {"Base Cost ($/m3)": torn.base_cost_dollar_m3, "Base Carbon": torn.base_carbon_kg_m3, "Max Swing": max(r.swing_dollar_m3 for r in torn.rows)})
        detail_df = pd.DataFrame([r.model_dump() for r in torn.rows])
        st.plotly_chart(px.bar(detail_df, y="parameter", x=["low_delta_dollar_m3", "high_delta_dollar_m3"], orientation="h", title=f"Tornado Sensitivity (±{torn.perturbation_pct:.0f}% Assumption Swing)"), use_container_width=True)
        render_export_bar("13.2", "Volume 1", inp, solver_cfg.backend, "optimal", True, {"base_cost": torn.base_cost_dollar_m3, "pert_pct": torn.perturbation_pct}, detail_df)

elif choice.startswith("14.2 "):
    target_recipe = st.sidebar.radio("Recipe to Independently Audit", ["1.1 Capital Rationing", "4.1 Mix Blending"])
    if st.button("Run Optimization", type="primary", key="run_v1_142"):
        if target_recipe.startswith("1.1"):
            raw = load_bytes_cached("vol01/capital_portfolio_expanded.json")
            prob = PortfolioProblem(**json.loads(raw))
            res = solve_capital_rationing(prob)
            audit = audit_capital_rationing_solution(prob, res)
            man = create_core_governance_manifest("1.1", raw, res.solver_backend, res.status, audit, {"objective": res.objective_value, "cost": res.total_cost}, ["Static cost estimates", "No escalation index"], "Elena Vance", "approved")
        else:
            mats_df, mb = load_or_upload_csv("v1_14_m", "vol01/mix_materials.csv", "Materials CSV (optional)")
            specs_df, sb = load_or_upload_csv("v1_14_s", "vol01/mix_specs.csv", "Specs CSV (optional)")
            res = solve_mix_blending(mats_df, specs_df, max_carbon_kg_m3=220.0, solver_cfg=solver_cfg)
            audit = audit_mix_blending_solution(mats_df, specs_df, res, max_carbon_kg_m3=220.0)
            raw = mb + sb
            man = create_core_governance_manifest("4.1", raw, solver_cfg.backend, res.status, audit, {"cost_per_m3": res.cost_per_m3, "carbon_per_m3": res.carbon_per_m3}, ["28-day strength proxy via binder"], "Devon Kestrel", "approved")
        st.session_state["res::v1_142"] = (audit, man, raw)
    if "res::v1_142" in st.session_state:
        audit, man, inp = st.session_state["res::v1_142"]
        render_solver_status_banner("ok" if audit.passed else "failed", label="Independent Feasibility Audit")
        render_scenario_comparison("v1_142", {"Checks Run": float(audit.n_checks), "Checks Failed": float(audit.n_failed), "Max Residual": audit.max_violation})
        detail_df = pd.DataFrame([c.model_dump() for c in audit.checks])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        with st.expander("Core SHA-256 Governance Manifest", expanded=True):
            st.json(man.model_dump())
        render_export_bar("14.2", "Volume 1", inp, man.solver_backend, man.solver_status, audit.passed, {"manifest_id": man.manifest_id, "checks": audit.n_checks}, detail_df)
