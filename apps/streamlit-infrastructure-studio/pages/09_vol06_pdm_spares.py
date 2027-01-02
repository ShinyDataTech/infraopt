"""Volume 6 · Recipes 6.6 & 6.6b: Predictive Maintenance (PdM) & Critical Spares."""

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
from components.ui_helpers import render_solver_status_banner  # noqa: E402
from infraopt.lifecycle.recipes.pdm_spares import (  # noqa: E402
    solve_pdm_and_spares,
    sweep_pdm_uncertainty_and_spares_service,
)

st.set_page_config(page_title="Vol 6 · PdM & Spares", layout="wide")
st.title("Recipes 6.6 & 6.6b: Predictive Maintenance & Critical-Spares Optimizer")

assets_df, ab = load_or_upload_csv("v6_6_a", "vol06/veridia_pdm_assets.csv", "PdM Assets CSV (optional)")
skus_df, sb = load_or_upload_csv("v6_6_s", "vol06/veridia_critical_spares.csv", "Critical Spares CSV (optional)")
max_lead = st.sidebar.slider("Max Planned Trigger Lead (days)", 15, 90, 60, 5)

tab1, tab2 = st.tabs(["6.6 PdM Triggers & Newsvendor Spares", "6.6b Sensor Uncertainty & Service Frontier"])

with tab1:
    if st.button("Run Optimization", type="primary", key="run_v6_6"):
        res = solve_pdm_and_spares(assets_df, skus_df, max_lead_days=max_lead)
        st.session_state["res::v6_6"] = (res, ab + sb)

    if "res::v6_6" in st.session_state:
        res, inp = st.session_state["res::v6_6"]
        render_solver_status_banner(res.status)
        render_scenario_comparison(
            "v6_6",
            {
                "Annual Holding Cost ($)": res.total_holding_cost_dollar_yr,
                "Expected PdM Cost ($)": res.total_expected_pdm_cost_dollar,
            },
        )
        spares_df = pd.DataFrame([s.model_dump() for s in res.spare_plans])
        pdm_df = pd.DataFrame([p.model_dump() for p in res.pdm_interventions])
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(px.bar(spares_df, x="sku_id", y="optimal_stock_qty", hover_data=["service_level_pct"], title="Optimal Critical Spares (Qty)"), use_container_width=True)
            st.dataframe(spares_df, use_container_width=True, hide_index=True)
        with c2:
            st.plotly_chart(px.bar(pdm_df, x="asset_id", y="optimal_trigger_lead_days", hover_data=["failure_prob_at_trigger"], title="Optimal Planned Intervention Lead (days)"), use_container_width=True)
            st.dataframe(pdm_df, use_container_width=True, hide_index=True)
        render_export_bar(
            "6.6",
            "Volume 6",
            inp,
            "scipy-stats",
            res.status,
            True,
            {"total_holding_cost_dollar_yr": res.total_holding_cost_dollar_yr, "total_expected_pdm_cost_dollar": res.total_expected_pdm_cost_dollar},
            spares_df,
        )

with tab2:
    if st.button("Run Optimization", type="primary", key="run_v6_6b"):
        rep = sweep_pdm_uncertainty_and_spares_service(assets_df, skus_df)
        st.session_state["res::v6_6b"] = (rep, ab + sb)
    if "res::v6_6b" in st.session_state:
        rep, inp = st.session_state["res::v6_6b"]
        render_solver_status_banner("ok")
        u_df = pd.DataFrame([p.model_dump() for p in rep.uncertainty_sweep])
        s_df = pd.DataFrame([p.model_dump() for p in rep.service_frontier])
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(px.line(u_df, x="rul_std_days", y="expected_intervention_cost_dollar", markers=True, title=f"Value of Better RUL Sensors ({rep.focus_asset_id})"), use_container_width=True)
        with c2:
            st.plotly_chart(px.line(s_df, x="total_holding_cost_dollar_yr", y="avg_service_level_pct", markers=True, title="Critical Spares Holding Cost vs. Service Level"), use_container_width=True)
        st.dataframe(s_df, use_container_width=True, hide_index=True)
        render_export_bar("6.6b", "Volume 6", inp, "scipy-stats", "ok", True, {"focus_asset": rep.focus_asset_id}, u_df)
