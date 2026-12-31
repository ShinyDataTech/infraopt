"""Volume 6 · Recipes 6.4 & 6.5: Cross-Sector Capital Allocation & Dig-Once Bundling."""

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
)
from infraopt.lifecycle.recipes.dig_once_bundling import solve_dig_once_bundling  # noqa: E402

st.set_page_config(page_title="Vol 6 · Capital & Dig-Once", layout="wide")
st.title("Recipes 6.4 & 6.5: Cross-Sector Capital Allocation & Dig-Once Bundling")

solver_cfg = render_solver_config_sidebar("vol06_cap")
tab1, tab2 = st.tabs(["6.4 Cross-Sector 10-Yr Capital MILP", "6.5 Dig-Once Corridor Bundling"])

with tab1:
    proj_df, pb = load_or_upload_csv(
        "v6_4_p", "vol06/cross_sector_projects.csv", "Cross-Sector Projects CSV"
    )
    budget = st.slider("Annual Unified Budget (NZD)", 800_000.0, 2_500_000.0, 1_400_000.0, 100_000.0, key="v6_4_b")
    disc = st.slider("Discount Rate", 0.01, 0.12, 0.05, 0.01, key="v6_4_d")
    if st.button("Run Optimization", type="primary", key="run_v6_4"):
        res = solve_cross_sector_capital_allocation(
            proj_df, annual_budget_nzd=budget, horizon_years=6, discount_rate=disc, solver_cfg=solver_cfg
        )
        st.session_state["res::v6_4"] = (res, pb)
    if "res::v6_4" in st.session_state:
        res, inp = st.session_state["res::v6_4"]
        render_solver_status_banner(res.status)
        render_scenario_comparison(
            "v6_4",
            {
                "Total Spend (NZD)": res.total_spend_nzd,
                "PV Risk Retired (NZD)": res.total_pv_risk_retired_nzd,
                "Portfolio BCR": res.portfolio_bcr,
            },
        )
        sched_df = pd.DataFrame([s.model_dump() for s in res.schedule]) if res.schedule else pd.DataFrame([{"note": "none"}])
        if res.schedule:
            st.plotly_chart(
                px.bar(sched_df, x="year", y="capex_nzd", color="sector", title="Annual Capital Spend by Sector (NZD)"),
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
            {"total_spend_nzd": res.total_spend_nzd, "portfolio_bcr": res.portfolio_bcr},
            sched_df,
        )

with tab2:
    do_df, db = load_or_upload_csv(
        "v6_5_d", "vol06/dig_once_projects.csv", "Dig-Once Projects CSV"
    )
    do_budget = st.slider("Annual Combined Budget (NZD)", 500_000.0, 2_000_000.0, 1_100_000.0, 50_000.0, key="v6_5_b")
    setup_mult = st.slider("Corridor Setup Cost Multiplier", 0.5, 2.0, 1.0, 0.1, key="v6_5_m")
    if st.button("Run Optimization", type="primary", key="run_v6_5"):
        setup_map = {"MainSt": 85_000.0 * setup_mult, "HighSt": 75_000.0 * setup_mult}
        res = solve_dig_once_bundling(do_df, setup_map, annual_budget_nzd=do_budget, horizon_years=5, solver_cfg=solver_cfg)
        st.session_state["res::v6_5"] = (res, db)
    if "res::v6_5" in st.session_state:
        res, inp = st.session_state["res::v6_5"]
        render_solver_status_banner(res.status)
        render_scenario_comparison(
            "v6_5",
            {
                "Corridor Openings": float(res.corridor_openings),
                "Shared Setup (NZD)": res.total_setup_cost_nzd,
                "Mobilization Savings (NZD)": res.mobilization_savings_nzd,
            },
        )
        sched_df = pd.DataFrame([s.model_dump() for s in res.schedule]) if res.schedule else pd.DataFrame([{"note": "none"}])
        if res.schedule:
            st.plotly_chart(
                px.bar(sched_df, x="year", y="direct_cost_nzd", color="corridor_id", barmode="group", title="Bundled Dig-Once Corridor Schedule"),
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
            {"mobilization_savings_nzd": res.mobilization_savings_nzd, "corridor_openings": res.corridor_openings},
            sched_df,
        )
