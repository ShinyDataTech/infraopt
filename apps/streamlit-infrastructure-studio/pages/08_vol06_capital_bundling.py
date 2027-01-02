"""Volume 6 · Recipes 6.4, 6.4b, 6.5 & 6.5b: Cross-Sector Capital Allocation & Dig-Once Bundling."""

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
from infraopt.lifecycle.recipes.cross_sector_budget import (  # noqa: E402
    solve_cross_sector_capital_allocation,
    sweep_cross_sector_budget_and_equity_floors,
)
from infraopt.lifecycle.recipes.dig_once_bundling import (  # noqa: E402
    compare_siloed_vs_dig_once_and_budget_sweep,
    solve_dig_once_bundling,
)

st.set_page_config(page_title="Vol 6 · Capital & Dig-Once", layout="wide")
st.title("Recipes 6.4–6.5b: Cross-Sector Capital Allocation & Dig-Once Bundling")

solver_cfg = render_solver_config_sidebar("vol06_cap")
tab1, tab2, tab3, tab4 = st.tabs([
    "6.4 Cross-Sector MILP",
    "6.4b Frontier & Equity Floors",
    "6.5 Dig-Once Bundling",
    "6.5b Siloed vs. Dig-Once Sweeps",
])

with tab1:
    proj_df, pb = load_or_upload_csv(
        "v6_4_p", "vol06/veridia_cross_sector_projects.csv", "Cross-Sector Projects CSV"
    )
    budget = st.slider("Annual Unified Budget ($)", 1_200_000.0, 3_500_000.0, 2_000_000.0, 100_000.0, key="v6_4_b")
    disc = st.slider("Discount Rate", 0.01, 0.12, 0.05, 0.01, key="v6_4_d")
    if st.button("Run Optimization", type="primary", key="run_v6_4"):
        res = solve_cross_sector_capital_allocation(
            proj_df, annual_budget_dollar=budget, horizon_years=10, discount_rate=disc, solver_cfg=solver_cfg
        )
        st.session_state["res::v6_4"] = (res, pb)
    if "res::v6_4" in st.session_state:
        res, inp = st.session_state["res::v6_4"]
        render_solver_status_banner(res.status)
        render_scenario_comparison(
            "v6_4",
            {
                "Total Spend ($)": res.total_spend_dollar,
                "PV Risk Retired ($)": res.total_pv_risk_retired_dollar,
                "Portfolio BCR": res.portfolio_bcr,
            },
        )
        sched_df = pd.DataFrame([s.model_dump() for s in res.schedule]) if res.schedule else pd.DataFrame([{"note": "none"}])
        if res.schedule:
            st.plotly_chart(
                px.bar(sched_df, x="year", y="capex_dollar", color="sector", title="Annual Capital Spend by Sector ($)"),
                use_container_width=True,
            )
            st.dataframe(sched_df, use_container_width=True, hide_index=True)
        render_export_bar(
            "6.4",
            "Volume 6",
            inp,
            solver_cfg.backend,
            res.status,
            res.status == "optimal",
            {"total_spend_dollar": res.total_spend_dollar, "portfolio_bcr": res.portfolio_bcr},
            sched_df,
        )

with tab2:
    proj2_df, pb2 = load_or_upload_csv(
        "v6_4b_p", "vol06/veridia_cross_sector_projects.csv", "Cross-Sector Projects CSV (6.4b)"
    )
    if st.button("Run Optimization", type="primary", key="run_v6_4b"):
        rep = sweep_cross_sector_budget_and_equity_floors(proj2_df)
        st.session_state["res::v6_4b"] = (rep, pb2)
    if "res::v6_4b" in st.session_state:
        rep, inp = st.session_state["res::v6_4b"]
        render_solver_status_banner(rep.base_plan.status)
        fr_df = pd.DataFrame([p.model_dump() for p in rep.budget_frontier])
        eq_df = pd.DataFrame([p.model_dump() for p in rep.equity_floor_sweep])
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                px.line(fr_df, x="annual_budget_dollar", y=["milp_pv_risk_retired_dollar", "greedy_pv_risk_retired_dollar"], markers=True, title="Budget Frontier: MILP vs. Greedy BCR ($)"),
                use_container_width=True,
            )
        with c2:
            st.plotly_chart(
                px.bar(eq_df, x="min_share_pct", y="price_of_equity_dollar", title="Price of Sector Equity Floors ($)"),
                use_container_width=True,
            )
        st.dataframe(eq_df, use_container_width=True, hide_index=True)
        render_export_bar("6.4b", "Volume 6", inp, solver_cfg.backend, rep.base_plan.status, True, {"base_bcr": rep.base_plan.portfolio_bcr}, fr_df)

with tab3:
    do_df, db = load_or_upload_csv(
        "v6_5_d", "vol06/veridia_dig_once_projects.csv", "Dig-Once Projects CSV"
    )
    do_budget = st.slider("Annual Combined Budget ($)", 700_000.0, 2_200_000.0, 1_200_000.0, 50_000.0, key="v6_5_b")
    setup_mult = st.slider("Corridor Setup Cost Multiplier", 0.5, 2.0, 1.0, 0.1, key="v6_5_m")
    if st.button("Run Optimization", type="primary", key="run_v6_5"):
        setup_map = {
            "Harbor_Blvd": 95_000.0 * setup_mult,
            "Civic_Spine": 85_000.0 * setup_mult,
            "Northridge_Ave": 70_000.0 * setup_mult,
            "Westring_Rd": 60_000.0 * setup_mult,
        }
        res = solve_dig_once_bundling(do_df, setup_map, annual_budget_dollar=do_budget, horizon_years=5, solver_cfg=solver_cfg)
        st.session_state["res::v6_5"] = (res, db)
    if "res::v6_5" in st.session_state:
        res, inp = st.session_state["res::v6_5"]
        render_solver_status_banner(res.status)
        render_scenario_comparison(
            "v6_5",
            {
                "Corridor Openings": float(res.corridor_openings),
                "Shared Setup ($)": res.total_setup_cost_dollar,
                "Mobilization Savings ($)": res.mobilization_savings_dollar,
            },
        )
        sched_df = pd.DataFrame([s.model_dump() for s in res.schedule]) if res.schedule else pd.DataFrame([{"note": "none"}])
        if res.schedule:
            st.plotly_chart(
                px.bar(sched_df, x="year", y="direct_cost_dollar", color="corridor_id", barmode="group", title="Bundled Dig-Once Corridor Schedule"),
                use_container_width=True,
            )
            st.dataframe(sched_df, use_container_width=True, hide_index=True)
        render_export_bar(
            "6.5",
            "Volume 6",
            inp,
            solver_cfg.backend,
            res.status,
            res.status == "optimal",
            {"mobilization_savings_dollar": res.mobilization_savings_dollar, "corridor_openings": res.corridor_openings},
            sched_df,
        )

with tab4:
    do2_df, db2 = load_or_upload_csv(
        "v6_5b_d", "vol06/veridia_dig_once_projects.csv", "Dig-Once Projects CSV (6.5b)"
    )
    if st.button("Run Optimization", type="primary", key="run_v6_5b"):
        setup_map = {"Harbor_Blvd": 95_000.0, "Civic_Spine": 85_000.0, "Northridge_Ave": 70_000.0, "Westring_Rd": 60_000.0}
        rep = compare_siloed_vs_dig_once_and_budget_sweep(do2_df, setup_map, annual_budget_dollar=1_200_000.0)
        st.session_state["res::v6_5b"] = (rep, db2)
    if "res::v6_5b" in st.session_state:
        rep, inp = st.session_state["res::v6_5b"]
        render_solver_status_banner(rep.integrated_plan.status)
        render_scenario_comparison(
            "v6_5b",
            {
                "Siloed Openings": float(rep.siloed_openings),
                "Integrated Openings": float(rep.integrated_plan.corridor_openings),
                "Net Savings vs. Siloed ($)": rep.net_savings_vs_siloed_dollar,
            },
        )
        m_df = pd.DataFrame([p.model_dump() for p in rep.multiplier_sweep])
        b_df = pd.DataFrame([p.model_dump() for p in rep.budget_sweep])
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(px.bar(m_df, x="setup_multiplier", y="mobilization_savings_dollar", title="Savings vs. Setup Cost Multiplier ($)"), use_container_width=True)
        with c2:
            st.plotly_chart(px.line(b_df, x="annual_budget_dollar", y="mobilization_savings_dollar", markers=True, title="Bundling Savings vs. Annual Budget ($)"), use_container_width=True)
        render_export_bar("6.5b", "Volume 6", inp, solver_cfg.backend, rep.integrated_plan.status, True, {"net_savings_vs_siloed_dollar": rep.net_savings_vs_siloed_dollar}, m_df)
