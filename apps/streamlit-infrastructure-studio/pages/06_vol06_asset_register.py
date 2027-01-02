"""Volume 6 · Recipes 6.1 & 6.1b: ISO 55000 Cross-Sector Asset Register Audit & Backlog."""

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
from infraopt.lifecycle.recipes.asset_audit import (  # noqa: E402
    audit_and_score_asset_register,
    compare_register_quality_and_backlog,
)

st.set_page_config(page_title="Vol 6 · Asset Register", layout="wide")
st.title("Recipes 6.1 & 6.1b: ISO 55000 Cross-Sector Asset Register Audit")

reg_df, raw_bytes = load_or_upload_csv(
    "v6_1_reg", "vol06/veridia_asset_register.csv", "Upload asset register CSV (optional)"
)
current_year = st.sidebar.number_input("Current Planning Year", 2020, 2040, 2026, 1)

tab1, tab2 = st.tabs(["6.1 Register Audit & Risk Matrix", "6.1b Quality Diff & 10-Yr Renewal Wave"])

with tab1:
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
                "Replacement Value ($)": rep.total_replacement_value_dollar,
                "Critical Assets": float(rep.tier_counts.get("critical", 0)),
                "High-Risk Assets": float(rep.tier_counts.get("high", 0)),
            },
        )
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
                "total_replacement_value_dollar": rep.total_replacement_value_dollar,
                "critical_count": rep.tier_counts.get("critical", 0),
            },
            scored_df,
        )

with tab2:
    if st.button("Run Optimization", type="primary", key="run_v6_1b"):
        rep = compare_register_quality_and_backlog(reg_df, current_year=int(current_year), horizon_years=10)
        st.session_state["res::v6_1b"] = (rep, raw_bytes)
    if "res::v6_1b" in st.session_state:
        rep, inp = st.session_state["res::v6_1b"]
        render_solver_status_banner("ok", label="Quality & Backlog Audit")
        render_scenario_comparison(
            "v6_1b",
            {
                "Dirty Invalid Rows": float(len(rep.dirty_audit.invalid_records)),
                "Dirty Duplicate IDs": float(len(rep.dirty_audit.duplicate_ids)),
                "Records Recovered": float(rep.records_recovered),
                "Value Recovered ($)": rep.value_recovered_dollar,
            },
        )
        sec_df = pd.DataFrame([s.model_dump() for s in rep.sector_backlog])
        wave_df = pd.DataFrame([w.model_dump() for w in rep.renewal_wave_10yr])
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                px.bar(sec_df, x="sector", y=["overdue_value_dollar", "critical_or_high_value_dollar"], barmode="group", title="Sector Overdue vs. Critical/High Value ($)"),
                use_container_width=True,
            )
            st.dataframe(sec_df, use_container_width=True, hide_index=True)
        with c2:
            st.plotly_chart(
                px.bar(wave_df, x="year", y="due_value_dollar", text="due_count", title="10-Year Replacement Renewal Wave ($)"),
                use_container_width=True,
            )
            st.dataframe(wave_df, use_container_width=True, hide_index=True)
        render_export_bar(
            "6.1b",
            "Volume 6",
            inp,
            "pandas/pydantic",
            "ok",
            True,
            {"records_recovered": rep.records_recovered, "value_recovered_dollar": rep.value_recovered_dollar},
            sec_df,
        )
