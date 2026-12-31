"""Recipe 6.12: Immutable SHA-256 governance manifest builder."""

import hashlib
import json
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field


class SignOffRecord(BaseModel):
    reviewer_name: str
    reviewer_role: str
    decision: Literal["pending", "approved", "overridden"] = "pending"
    notes: str = ""
    signed_at_utc: str | None = None


class GovernanceManifest(BaseModel):
    manifest_id: str
    recipe_id: str
    volume: str
    generated_at_utc: str
    input_sha256: str
    solver_backend: str
    solver_status: str
    feasibility_audit_passed: bool
    drift_fallback_active: bool = False
    safety_shield_intervened: bool = False
    summary_kpis: dict[str, float | int | str] = Field(default_factory=dict)
    sign_off: SignOffRecord


def compute_bytes_sha256(payload: bytes) -> str:
    """Compute a deterministic SHA-256 hex digest for any input payload."""
    return hashlib.sha256(payload).hexdigest()


def build_governance_manifest(
    recipe_id: str,
    volume: str,
    input_bytes: bytes,
    solver_backend: str,
    solver_status: str,
    feasibility_audit_passed: bool,
    summary_kpis: dict[str, float | int | str],
    reviewer_name: str = "Unassigned",
    reviewer_role: str = "Principal Engineer",
    decision: Literal["pending", "approved", "overridden"] = "pending",
    notes: str = "",
    drift_fallback_active: bool = False,
    safety_shield_intervened: bool = False,
) -> GovernanceManifest:
    """Assemble an immutable, auditable governance manifest for any infraopt optimization run."""
    now_utc = datetime.now(UTC).isoformat()
    input_hash = compute_bytes_sha256(input_bytes)
    short_id = hashlib.sha256(f"{recipe_id}:{now_utc}:{input_hash}".encode()).hexdigest()[:12]

    sign_off = SignOffRecord(
        reviewer_name=reviewer_name,
        reviewer_role=reviewer_role,
        decision=decision,
        notes=notes,
        signed_at_utc=now_utc if decision in {"approved", "overridden"} else None,
    )

    return GovernanceManifest(
        manifest_id=f"INFRA-{short_id.upper()}",
        recipe_id=recipe_id,
        volume=volume,
        generated_at_utc=now_utc,
        input_sha256=input_hash,
        solver_backend=solver_backend,
        solver_status=solver_status,
        feasibility_audit_passed=feasibility_audit_passed,
        drift_fallback_active=drift_fallback_active,
        safety_shield_intervened=safety_shield_intervened,
        summary_kpis=summary_kpis,
        sign_off=sign_off,
    )


def export_manifest_json(manifest: GovernanceManifest) -> str:
    """Serialize a GovernanceManifest to formatted JSON for archival or Streamlit download."""
    return json.dumps(manifest.model_dump(), indent=2)
