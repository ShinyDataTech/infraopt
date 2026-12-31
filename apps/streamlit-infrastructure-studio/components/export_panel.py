"""Shared JSON governance manifest and multi-sheet Excel (.xlsx) export bar."""

import io
from typing import Any

import pandas as pd
import streamlit as st

from infraopt.lifecycle.recipes.governance_manifest import (
    build_governance_manifest,
    export_manifest_json,
)


@st.cache_data(show_spinner=False)
def build_excel_bytes(
    summary_df: pd.DataFrame,
    detail_df: pd.DataFrame,
    governance_df: pd.DataFrame,
) -> bytes:
    """Package Summary, Details, and Governance sheets into a single Excel (.xlsx) workbook."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        detail_df.to_excel(writer, sheet_name="Details", index=False)
        governance_df.to_excel(writer, sheet_name="Governance", index=False)
    return buffer.getvalue()


def render_export_bar(
    recipe_id: str,
    volume: str,
    input_bytes: bytes,
    solver_backend: str,
    solver_status: str,
    feasibility_audit_passed: bool,
    summary_kpis: dict[str, float | int | str],
    detail_df: pd.DataFrame,
    drift_fallback_active: bool = False,
    safety_shield_intervened: bool = False,
    key_prefix: str | None = None,
) -> None:
    """Render sign-off controls, append to session audit log, and offer JSON + Excel downloads."""
    kp = key_prefix or recipe_id.replace(".", "_")
    st.divider()
    st.subheader("Governance Sign-Off & Audit Export")

    with st.expander("Reviewer Sign-Off Metadata", expanded=False):
        r1, r2, r3 = st.columns(3)
        reviewer_name = r1.text_input("Reviewer Name", value="Unassigned", key=f"{kp}_rev_name")
        reviewer_role = r2.text_input(
            "Reviewer Role", value="Principal Engineer", key=f"{kp}_rev_role"
        )
        decision = r3.selectbox(
            "Decision",
            options=["pending", "approved", "overridden"],
            key=f"{kp}_rev_dec",
        )
        notes = st.text_input("Sign-off / Override Notes", value="", key=f"{kp}_rev_notes")

    manifest = build_governance_manifest(
        recipe_id=recipe_id,
        volume=volume,
        input_bytes=input_bytes,
        solver_backend=solver_backend,
        solver_status=solver_status,
        feasibility_audit_passed=feasibility_audit_passed,
        summary_kpis=summary_kpis,
        reviewer_name=reviewer_name,
        reviewer_role=reviewer_role,
        decision=decision,
        notes=notes,
        drift_fallback_active=drift_fallback_active,
        safety_shield_intervened=safety_shield_intervened,
    )

    # Record latest run per recipe in session audit log
    audit_log: list[dict[str, Any]] = st.session_state.setdefault("audit_log", [])
    entry = manifest.model_dump()
    if not audit_log or audit_log[-1].get("recipe_id") != recipe_id or audit_log[-1].get("input_sha256") != manifest.input_sha256:
        audit_log.append(entry)
        if len(audit_log) > 100:
            st.session_state["audit_log"] = audit_log[-100:]

    summary_df = pd.DataFrame(
        [{"metric": k, "value": str(v)} for k, v in summary_kpis.items()]
    )
    gov_flat = {
        "manifest_id": manifest.manifest_id,
        "recipe_id": manifest.recipe_id,
        "volume": manifest.volume,
        "generated_at_utc": manifest.generated_at_utc,
        "input_sha256": manifest.input_sha256,
        "solver_backend": manifest.solver_backend,
        "solver_status": manifest.solver_status,
        "feasibility_audit_passed": manifest.feasibility_audit_passed,
        "drift_fallback_active": manifest.drift_fallback_active,
        "safety_shield_intervened": manifest.safety_shield_intervened,
        "reviewer_name": manifest.sign_off.reviewer_name,
        "reviewer_role": manifest.sign_off.reviewer_role,
        "decision": manifest.sign_off.decision,
        "notes": manifest.sign_off.notes,
    }
    governance_df = pd.DataFrame(
        [{"field": k, "value": str(v)} for k, v in gov_flat.items()]
    )

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            label="Download Governance Manifest (JSON)",
            data=export_manifest_json(manifest),
            file_name=f"{recipe_id}_governance_manifest.json",
            mime="application/json",
            use_container_width=True,
            key=f"{kp}_dl_json",
        )
    with c2:
        xlsx = build_excel_bytes(summary_df, detail_df, governance_df)
        st.download_button(
            label="Download Workbook (Excel .xlsx)",
            data=xlsx,
            file_name=f"{recipe_id}_results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            key=f"{kp}_dl_xlsx",
        )
    st.caption(f"Manifest ID: `{manifest.manifest_id}` | Input SHA-256: `{manifest.input_sha256[:16]}...`")
