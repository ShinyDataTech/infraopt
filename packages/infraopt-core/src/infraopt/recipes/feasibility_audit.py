"""Recipe 14.2: Independent post-solve feasibility auditor & SHA-256 governance manifest."""

import hashlib
import platform
from datetime import UTC, datetime

import pandas as pd
from pydantic import BaseModel

from infraopt.recipes.blending import MixBlendResult
from infraopt.schemas.portfolio import PortfolioProblem, SolveResult


class ConstraintCheck(BaseModel):
    name: str
    lhs_value: float
    rhs_limit: float
    operator: str
    residual: float
    passed: bool


class FeasibilityAuditReport(BaseModel):
    recipe_id: str
    passed: bool
    n_checks: int
    n_failed: int
    max_violation: float
    checks: list[ConstraintCheck]


def audit_capital_rationing_solution(
    problem: PortfolioProblem,
    result: SolveResult,
    tol: float = 1e-4,
) -> FeasibilityAuditReport:
    """Independently re-evaluate every constraint of a capital rationing solution."""
    selected = set(result.selected_ids)
    checks: list[ConstraintCheck] = []
    chosen_by_asset: dict[str, int] = {}
    spend_by_period: dict[int, float] = {b.period: 0.0 for b in problem.budgets}
    crew_by_period: dict[int, float] = {b.period: 0.0 for b in problem.budgets}
    budget_map = {b.period: b for b in problem.budgets}

    for c in problem.candidates:
        key = f"{c.asset_id}@T{c.period}"
        is_sel = key in selected
        if is_sel:
            spend_by_period[c.period] += float(c.cost)
            crew_by_period[c.period] += float(c.crew_days)
            chosen_by_asset[c.asset_id] = chosen_by_asset.get(c.asset_id, 0) + 1
        if c.mandatory:
            val = 1.0 if is_sel else 0.0
            checks.append(
                ConstraintCheck(
                    name=f"mandatory_{key}",
                    lhs_value=val,
                    rhs_limit=1.0,
                    operator="==",
                    residual=round(abs(val - 1.0), 6),
                    passed=abs(val - 1.0) <= tol,
                )
            )

    for period, pb in sorted(budget_map.items()):
        s_val = spend_by_period[period]
        viol = max(0.0, s_val - pb.budget)
        checks.append(
            ConstraintCheck(
                name=f"budget_period_{period}",
                lhs_value=round(s_val, 2),
                rhs_limit=round(pb.budget, 2),
                operator="<=",
                residual=round(viol, 4),
                passed=viol <= tol,
            )
        )
        cr_val = crew_by_period[period]
        cr_viol = max(0.0, cr_val - pb.crew_limit)
        checks.append(
            ConstraintCheck(
                name=f"crew_limit_period_{period}",
                lhs_value=round(cr_val, 2),
                rhs_limit=round(pb.crew_limit, 2),
                operator="<=",
                residual=round(cr_viol, 4),
                passed=cr_viol <= tol,
            )
        )

    for asset_id, cnt in sorted(chosen_by_asset.items()):
        viol = max(0.0, float(cnt - 1))
        checks.append(
            ConstraintCheck(
                name=f"at_most_once_{asset_id}",
                lhs_value=float(cnt),
                rhs_limit=1.0,
                operator="<=",
                residual=viol,
                passed=viol <= tol,
            )
        )

    n_fail = sum(1 for ch in checks if not ch.passed)
    max_v = max((ch.residual for ch in checks), default=0.0)
    return FeasibilityAuditReport(
        recipe_id="1.1_capital_rationing",
        passed=n_fail == 0,
        n_checks=len(checks),
        n_failed=n_fail,
        max_violation=round(max_v, 6),
        checks=checks,
    )


def audit_mix_blending_solution(
    materials_df: pd.DataFrame,
    specs_df: pd.DataFrame,
    result: MixBlendResult,
    target_mass_kg_m3: float = 2400.0,
    max_carbon_kg_m3: float = 260.0,
    tol: float = 0.25,
) -> FeasibilityAuditReport:
    """Independently re-evaluate mass balance, carbon cap, bounds, and quality specs for a mix."""
    idx = materials_df.copy()
    idx["material_id"] = idx["material_id"].astype(str)
    idx = idx.set_index("material_id")
    checks: list[ConstraintCheck] = []

    tot_mass = sum(float(v) for v in result.mix_kg_m3.values())
    m_res = abs(tot_mass - target_mass_kg_m3)
    checks.append(
        ConstraintCheck(
            name="mass_balance_kg_m3",
            lhs_value=round(tot_mass, 2),
            rhs_limit=round(target_mass_kg_m3, 2),
            operator="==",
            residual=round(m_res, 4),
            passed=m_res <= tol,
        )
    )

    tot_carb = sum(float(idx.loc[m, "carbon_per_kg"]) * float(q) for m, q in result.mix_kg_m3.items())
    c_viol = max(0.0, tot_carb - max_carbon_kg_m3)
    checks.append(
        ConstraintCheck(
            name="carbon_cap_kg_m3",
            lhs_value=round(tot_carb, 2),
            rhs_limit=round(max_carbon_kg_m3, 2),
            operator="<=",
            residual=round(c_viol, 4),
            passed=c_viol <= tol,
        )
    )

    for m, q in result.mix_kg_m3.items():
        ub = float(idx.loc[m, "max_kg_m3"])
        viol = max(0.0, -float(q), float(q) - ub)
        checks.append(
            ConstraintCheck(
                name=f"bound_{m}",
                lhs_value=round(float(q), 2),
                rhs_limit=round(ub, 2),
                operator="<=",
                residual=round(viol, 4),
                passed=viol <= tol,
            )
        )

    for row in specs_df.itertuples(index=False):
        attr = str(row.attr)
        val = sum(float(idx.loc[m, attr]) * float(q) for m, q in result.mix_kg_m3.items())
        if pd.notna(row.min_val):
            viol = max(0.0, float(row.min_val) - val)
            checks.append(
                ConstraintCheck(
                    name=f"{attr}_min",
                    lhs_value=round(val, 2),
                    rhs_limit=round(float(row.min_val), 2),
                    operator=">=",
                    residual=round(viol, 4),
                    passed=viol <= tol,
                )
            )
        if pd.notna(row.max_val):
            viol = max(0.0, val - float(row.max_val))
            checks.append(
                ConstraintCheck(
                    name=f"{attr}_max",
                    lhs_value=round(val, 2),
                    rhs_limit=round(float(row.max_val), 2),
                    operator="<=",
                    residual=round(viol, 4),
                    passed=viol <= tol,
                )
            )

    n_fail = sum(1 for ch in checks if not ch.passed)
    max_v = max((ch.residual for ch in checks), default=0.0)
    return FeasibilityAuditReport(
        recipe_id="4.1_mix_blending",
        passed=n_fail == 0,
        n_checks=len(checks),
        n_failed=n_fail,
        max_violation=round(max_v, 6),
        checks=checks,
    )


class CoreGovernanceManifest(BaseModel):
    manifest_id: str
    recipe_id: str
    generated_at_utc: str
    python_version: str
    input_sha256: str
    solver_backend: str
    solver_status: str
    feasibility_passed: bool
    summary_kpis: dict[str, float | int | str]
    assumptions: list[str]
    reviewer_name: str
    decision: str


def create_core_governance_manifest(
    recipe_id: str,
    input_bytes: bytes,
    solver_backend: str,
    solver_status: str,
    audit_report: FeasibilityAuditReport,
    summary_kpis: dict[str, float | int | str],
    assumptions: list[str] | None = None,
    reviewer_name: str = "Unassigned",
    decision: str = "pending",
) -> CoreGovernanceManifest:
    """Create a tamper-evident SHA-256 governance manifest for an infraopt-core run."""
    digest = hashlib.sha256(input_bytes).hexdigest()
    now_utc = datetime.now(UTC).isoformat()
    mid = hashlib.sha256(f"{recipe_id}:{digest}:{now_utc}".encode()).hexdigest()[:12].upper()
    return CoreGovernanceManifest(
        manifest_id=f"MAN-{mid}",
        recipe_id=recipe_id,
        generated_at_utc=now_utc,
        python_version=platform.python_version(),
        input_sha256=digest,
        solver_backend=solver_backend,
        solver_status=solver_status,
        feasibility_passed=audit_report.passed,
        summary_kpis=summary_kpis,
        assumptions=assumptions or [],
        reviewer_name=reviewer_name,
        decision=decision,
    )
