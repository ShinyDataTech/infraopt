"""Volume 6 · Recipes 6.11–6.12b: Policy Auditor, Grounding Guard & Safe-AI Portfolio Gate."""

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
from infraopt.lifecycle.recipes.governance_manifest import (  # noqa: E402
    build_governance_manifest,
    verify_manifest_integrity_and_portfolio_gate,
)
from infraopt.lifecycle.recipes.run_brief_auditor import (  # noqa: E402
    PolicyRequest,
    audit_policy_and_build_brief,
    audit_policy_scenario_suite,
)

st.set_page_config(page_title="Vol 6 · Governance Copilot", layout="wide")
st.title("Recipes 6.11–6.12b: Policy Brief Auditor & Enterprise Governance Gate")

st.info(
    "Strict AI separation rule: Policy auditing and executive brief drafting operate strictly "
    "in the translation/reporting layer using verified solver numbers—never inventing outputs."
)

tab1, tab2, tab3 = st.tabs([
    "6.11 Policy Auditor & Brief",
    "6.11b Suite & Hallucination Guard",
    "6.12b SHA-256 Portfolio Gate",
])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        scenario_name = st.text_input("Scenario Name", value="2027 Balanced Capital Plan")
        annual_budget = st.number_input("Annual Budget ($)", 100_000.0, 50_000_000.0, 2_000_000.0, 100_000.0)
        mandatory_cost = st.number_input("Mandatory Projects Cost ($)", 0.0, 50_000_000.0, 750_000.0, 50_000.0)
        max_carbon = st.number_input("Carbon Cap (tCO2e)", 0.0, 100_000.0, 1_500.0, 50.0)
    with c2:
        water_share = st.slider("Min Water Equity Share", 0.0, 1.0, 0.25, 0.05)
        power_share = st.slider("Min Power Equity Share", 0.0, 1.0, 0.20, 0.05)
        spend_dollar = st.number_input("Verified Solver Spend ($)", 0.0, 50_000_000.0, 1_850_000.0, 50_000.0)
        risk_retired = st.number_input("Verified Discounted Risk Retired ($)", 0.0, 100_000_000.0, 3_620_000.0, 50_000.0)
        carbon_val = st.number_input("Verified Lifecycle Carbon (tCO2e)", 0.0, 100_000.0, 1_320.0, 50.0)

    if st.button("Run Optimization", type="primary", key="run_v6_11"):
        policy = PolicyRequest(
            scenario_name=scenario_name,
            annual_budget_dollar=annual_budget,
            min_sector_shares={"water": water_share, "power": power_share},
            mandatory_projects_cost_dollar=mandatory_cost,
            max_carbon_tco2e=max_carbon,
        )
        report = audit_policy_and_build_brief(
            policy=policy,
            solver_status="optimal" if mandatory_cost <= annual_budget and (water_share + power_share) <= 1.0 else "infeasible",
            total_spend_dollar=spend_dollar,
            total_risk_retired_dollar=risk_retired,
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

with tab2:
    if st.button("Run Optimization", type="primary", key="run_v6_11b"):
        rep = audit_policy_scenario_suite()
        st.session_state["res::v6_11b"] = (rep, b"vol06_policy_suite")
    if "res::v6_11b" in st.session_state:
        rep, inp = st.session_state["res::v6_11b"]
        render_solver_status_banner("ok", label="Policy Suite Audit")
        sc_df = pd.DataFrame([{"scenario": s.scenario_name, "valid": s.is_valid_pre_solve, "errors": len(s.blocking_errors), "warnings": len(s.warnings)} for s in rep.scenarios])
        gr_df = pd.DataFrame([g.model_dump() for g in rep.grounding_checks])
        st.dataframe(sc_df, use_container_width=True, hide_index=True)
        st.dataframe(gr_df, use_container_width=True, hide_index=True)
        render_export_bar("6.11b", "Volume 6", inp, "pydantic-auditor", "ok", True, {"valid_count": rep.valid_count, "blocked_count": rep.blocked_count}, gr_df)

with tab3:
    tamper_sim = st.checkbox("Simulate SHA-256 tamper on Volume 5 manifest", value=False)
    if st.button("Run Optimization", type="primary", key="run_v6_12b"):
        payloads = {
            "v2": b"vol02,safe_rl_corridor,ok",
            "v3": b"vol03,pressure_shield,ok",
            "v4": b"vol04,inverter_shield,intervened",
            "v5": b"vol05,hvac_shield,ok",
        }
        m2 = build_governance_manifest("2.12b", "Volume 2", payloads["v2"], "highs", "optimal", True, {"trips": 0}, "Claire Sterling", decision="approved")
        m3 = build_governance_manifest("3.12b", "Volume 3", payloads["v3"], "highs", "optimal", True, {"violations": 0}, "Claire Sterling", decision="approved")
        m4 = build_governance_manifest("4.12b", "Volume 4", payloads["v4"], "scipy-qp", "projected", True, {"overrides": 3}, "Claire Sterling", decision="approved", safety_shield_intervened=True)
        m5 = build_governance_manifest("5.12b", "Volume 5", payloads["v5"], "scipy-qp", "projected", True, {"overrides": 8}, "Claire Sterling", decision="approved")
        check_p5 = b"TAMPERED_PAYLOAD" if tamper_sim else payloads["v5"]
        rep = verify_manifest_integrity_and_portfolio_gate([(m2, payloads["v2"]), (m3, payloads["v3"]), (m4, payloads["v4"]), (m5, check_p5)])
        st.session_state["res::v6_12b"] = (rep, check_p5)
    if "res::v6_12b" in st.session_state:
        rep, inp = st.session_state["res::v6_12b"]
        render_solver_status_banner("ok" if rep.overall_release_decision == "APPROVED" else ("warning" if rep.overall_release_decision == "HOLD_FOR_REVIEW" else "failed"), label=f"Release Gate: {rep.overall_release_decision}")
        g_df = pd.DataFrame([g.model_dump() for g in rep.sector_gates])
        st.dataframe(g_df, use_container_width=True, hide_index=True)
        render_export_bar("6.12b", "Volume 6", inp, "sha256-gate", rep.overall_release_decision, rep.tampered_count == 0, {"overall_release_decision": rep.overall_release_decision, "tampered_count": rep.tampered_count}, g_df)
