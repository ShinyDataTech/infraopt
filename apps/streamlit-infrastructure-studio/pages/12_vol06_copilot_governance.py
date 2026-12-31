"""Volume 6 · Recipes 6.11 & 6.12: Policy Auditor, Executive Brief & Governance Manifest."""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from components.export_panel import render_export_bar  # noqa: E402
from components.ui_helpers import render_solver_status_banner  # noqa: E402
from infraopt.lifecycle.recipes.run_brief_auditor import (  # noqa: E402
    PolicyRequest,
    audit_policy_and_build_brief,
)

st.set_page_config(page_title="Vol 6 · Governance Copilot", layout="wide")
st.title("Recipes 6.11 & 6.12: Policy Brief Auditor & Governance Manifests")

st.info(
    "Strict AI separation rule: Policy auditing and executive brief drafting operate strictly "
    "in the translation/reporting layer using verified solver numbers—never inventing outputs."
)

c1, c2 = st.columns(2)
with c1:
    scenario_name = st.text_input("Scenario Name", value="2027 Balanced Capital Plan")
    annual_budget = st.number_input("Annual Budget (NZD)", 100_000.0, 50_000_000.0, 2_000_000.0, 100_000.0)
    mandatory_cost = st.number_input("Mandatory Projects Cost (NZD)", 0.0, 50_000_000.0, 750_000.0, 50_000.0)
    max_carbon = st.number_input("Carbon Cap (tCO2e)", 0.0, 100_000.0, 1_500.0, 50.0)
with c2:
    water_share = st.slider("Min Water Equity Share", 0.0, 1.0, 0.25, 0.05)
    power_share = st.slider("Min Power Equity Share", 0.0, 1.0, 0.20, 0.05)
    spend_nzd = st.number_input("Verified Solver Spend (NZD)", 0.0, 50_000_000.0, 1_850_000.0, 50_000.0)
    risk_retired = st.number_input("Verified Discounted Risk Retired (NZD)", 0.0, 100_000_000.0, 3_620_000.0, 50_000.0)
    carbon_val = st.number_input("Verified Lifecycle Carbon (tCO2e)", 0.0, 100_000.0, 1_320.0, 50.0)

if st.button("Run Optimization", type="primary", key="run_v6_11"):
    policy = PolicyRequest(
        scenario_name=scenario_name,
        annual_budget_nzd=annual_budget,
        min_sector_shares={"water": water_share, "power": power_share},
        mandatory_projects_cost_nzd=mandatory_cost,
        max_carbon_tco2e=max_carbon,
    )
    report = audit_policy_and_build_brief(
        policy=policy,
        solver_status="optimal" if mandatory_cost <= annual_budget and (water_share + power_share) <= 1.0 else "infeasible",
        total_spend_nzd=spend_nzd,
        total_risk_retired_nzd=risk_retired,
        binding_constraints=["annual_budget", "mandatory_deadlines"],
        carbon_tco2e=carbon_val,
    )
    payload = json.dumps(policy.model_dump(), indent=2).encode("utf-8")
    st.session_state["res::v6_11"] = (report, payload)

if "res::v6_11" in st.session_state:
    report, inp = st.session_state["res::v6_11"]
    render_solver_status_banner("ok" if report.is_valid_pre_solve else "failed", label="Pre-Solve Policy Audit")
    for err in report.blocking_errors:
        st.error(err)
    for warn in report.warnings:
        st.warning(warn)
    st.markdown(report.executive_brief_md)
    st.download_button(
        label="Download Executive Brief (Markdown)",
        data=report.executive_brief_md,
        file_name="executive_scenario_brief.md",
        mime="text/markdown",
    )
    detail_df = pd.DataFrame(
        [{"type": "error", "message": e} for e in report.blocking_errors]
        + [{"type": "warning", "message": w} for w in report.warnings]
        or [{"type": "info", "message": "No pre-solve warnings or errors"}]
    )
    render_export_bar(
        "6.11-6.12",
        "Volume 6",
        inp,
        "pydantic-auditor",
        "ok" if report.is_valid_pre_solve else "blocked",
        report.is_valid_pre_solve,
        {"scenario_name": report.scenario_name, "is_valid_pre_solve": report.is_valid_pre_solve},
        detail_df,
    )
