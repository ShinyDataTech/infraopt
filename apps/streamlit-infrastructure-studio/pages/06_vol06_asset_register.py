"""Volume 6 · Recipe 6.1: ISO 55000 Cross-Sector Asset Register Audit."""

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
from infraopt.lifecycle.recipes.asset_audit import audit_and_score_asset_register  # noqa: E402

st.set_page_config(page_title="Vol 6 · Asset Register", layout="wide")
st.title("Recipe 6.1: ISO 55000 Cross-Sector Asset Register Audit")

reg_df, raw_bytes = load_or_upload_csv(
    "v6_1_reg", "vol06/asset_register.csv", "Upload asset_register.csv (optional)"
)
current_year = st.sidebar.number_input("Current Planning Year", 2020, 2040, 2026, 1)

st.dataframe(reg_df, use_container_width=True, hide_index=True)

if st.button("Run Optimization", type="primary", key="run_v6_1"):
    rep = audit_and_score_asset_register(reg_df, current_year=int(current_year))
    st.session_state["res::v6_1"] = (rep, raw_bytes)

if "res::v6_1" in st.session_state:
    rep, inp = st.session_state["res::v6_1"]
    render_solver_status_banner("ok" if rep.passed else "failed", label="Audit Status")
    render_scenario_comparison(
        "v6_1",
        {
            "Total Assets": float(rep.total_assets),
            "Replacement Value (NZD)": rep.total_replacement_value_nzd,
            "Critical Assets": float(rep.tier_counts.get("critical", 0)),
            "High-Risk Assets": float(rep.tier_counts.get("high", 0)),
        },
    )
    if rep.issues:
        for iss in rep.issues:
            st.warning(iss)
    scored_df = pd.DataFrame([a.model_dump() for a in rep.scored_assets])
    if not scored_df.empty:
        fig = px.scatter(
            scored_df,
            x="condition_state",
            y="cof_score",
            size="risk_score",
            color="sector",
            hover_data=["asset_id", "risk_tier", "remaining_life_yr"],
            title="Cross-Sector Condition vs. Consequence Risk Matrix",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(scored_df, use_container_width=True, hide_index=True)
    render_export_bar(
        "6.1",
        "Volume 6",
        inp,
        "pandas/pydantic",
        "ok" if rep.passed else "issues",
        rep.passed,
        {
            "total_assets": rep.total_assets,
            "total_replacement_value_nzd": rep.total_replacement_value_nzd,
            "critical_count": rep.tier_counts.get("critical", 0),
        },
        scored_df,
    )
