"""Recipe 6.12 & 6.12b: Immutable SHA-256 governance manifest builder & cross-sector gatekeeper."""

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


class SectorGateStatus(BaseModel):
    volume: str
    recipe_id: str
    sha256_verified: bool
    gate_decision: Literal["PASS", "REVIEW", "BLOCK"]
    reason: str


class PortfolioGateReport(BaseModel):
    total_manifests: int
    passed_count: int
    review_count: int
    blocked_count: int
    tampered_count: int
    overall_release_decision: Literal["APPROVED", "HOLD_FOR_REVIEW", "BLOCKED"]
    sector_gates: list[SectorGateStatus]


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


def verify_manifest_integrity_and_portfolio_gate(
    manifest_payload_pairs: list[tuple[GovernanceManifest, bytes]],
) -> PortfolioGateReport:
    """Recipe 6.12b: Verify SHA-256 input integrity and evaluate cross-sector Safe-AI release gates."""
    gates: list[SectorGateStatus] = []
    passed = review = blocked = tampered = 0

    for manifest, payload in manifest_payload_pairs:
        recomputed = compute_bytes_sha256(payload)
        sha_ok = recomputed == manifest.input_sha256
        if not sha_ok:
            tampered += 1
            blocked += 1
            gates.append(
                SectorGateStatus(
                    volume=manifest.volume,
                    recipe_id=manifest.recipe_id,
                    sha256_verified=False,
                    gate_decision="BLOCK",
                    reason="SHA-256 input mismatch (possible tamper or stale artifact)",
                )
            )
            continue

        if not manifest.feasibility_audit_passed or manifest.solver_status.lower() in {"infeasible", "failed", "error"}:
            blocked += 1
            gates.append(
                SectorGateStatus(
                    volume=manifest.volume,
                    recipe_id=manifest.recipe_id,
                    sha256_verified=True,
                    gate_decision="BLOCK",
                    reason=f"Solver/feasibility gate failed ({manifest.solver_status})",
                )
            )
        elif manifest.drift_fallback_active or manifest.safety_shield_intervened or manifest.sign_off.decision == "pending":
            review += 1
            reasons = []
            if manifest.drift_fallback_active:
                reasons.append("drift fallback active")
            if manifest.safety_shield_intervened:
                reasons.append("safety shield intervened")
            if manifest.sign_off.decision == "pending":
                reasons.append("human sign-off pending")
            gates.append(
                SectorGateStatus(
                    volume=manifest.volume,
                    recipe_id=manifest.recipe_id,
                    sha256_verified=True,
                    gate_decision="REVIEW",
                    reason="; ".join(reasons),
                )
            )
        else:
            passed += 1
            gates.append(
                SectorGateStatus(
                    volume=manifest.volume,
                    recipe_id=manifest.recipe_id,
                    sha256_verified=True,
                    gate_decision="PASS",
                    reason="Integrity verified, feasible, signed off",
                )
            )

    overall: Literal["APPROVED", "HOLD_FOR_REVIEW", "BLOCKED"]
    if blocked > 0:
        overall = "BLOCKED"
    elif review > 0:
        overall = "HOLD_FOR_REVIEW"
    else:
        overall = "APPROVED"

    return PortfolioGateReport(
        total_manifests=len(gates),
        passed_count=passed,
        review_count=review,
        blocked_count=blocked,
        tampered_count=tampered,
        overall_release_decision=overall,
        sector_gates=gates,
    )
