"""Volume 6 · Recipe 6.6: Predictive Maintenance (PdM) & Critical Spares."""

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
from infraopt.lifecycle.recipes.pdm_spares import solve_pdm_and_spares  # noqa: E402

st.set_page_config(page_title="Vol 6 · PdM & Spares", layout="wide")
st.title("Recipe 6.6: Predictive Maintenance & Critical-Spares Optimizer")

assets_df, ab = load_or_upload_csv("v6_6_a", "vol06/pdm_assets.csv", "PdM Assets CSV (optional)")
skus_df, sb = load_or_upload_csv("v6_6_s", "vol06/critical_spares.csv", "Critical Spares CSV (optional)")
max_lead = st.sidebar.slider("Max Planned Trigger Lead (days)", 15, 90, 60, 5)

if st.button("Run Optimization", type="primary", key="run_v6_6"):
    res = solve_pdm_and_spares(assets_df, skus_df, max_lead_days=max_lead)
    st.session_state["res::v6_6"] = (res, ab + sb)

if "res::v6_6" in st.session_state:
    res, inp = st.session_state["res::v6_6"]
    render_solver_status_banner(res.status)
    render_scenario_comparison(
        "v6_6",
        {
            "Annual Holding Cost (NZD)": res.total_holding_cost_nzd_yr,
            "Expected PdM Cost (NZD)": res.total_expected_pdm_cost_nzd,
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
        {"total_holding_cost_nzd_yr": res.total_holding_cost_nzd_yr, "total_expected_pdm_cost_nzd": res.total_expected_pdm_cost_nzd},
        spares_df,
    )
