"""Recipe 6.11 & 6.11b: Policy formulation auditor, grounded brief generator & hallucination guard."""

import re
from datetime import UTC, datetime

from pydantic import BaseModel, Field


class PolicyRequest(BaseModel):
    scenario_name: str
    annual_budget_dollar: float = Field(..., gt=0.0)
    min_sector_shares: dict[str, float] = Field(default_factory=dict)
    mandatory_projects_cost_dollar: float = Field(default=0.0, ge=0.0)
    max_carbon_tco2e: float | None = Field(default=None, ge=0.0)


class FormulationAuditReport(BaseModel):
    scenario_name: str
    is_valid_pre_solve: bool
    warnings: list[str]
    blocking_errors: list[str]
    executive_brief_md: str


class GroundingCheckResult(BaseModel):
    draft_label: str
    cited_numbers: list[float]
    unverified_numbers: list[float]
    hallucination_detected: bool
    passed: bool


class PolicySuiteAuditReport(BaseModel):
    scenarios: list[FormulationAuditReport]
    valid_count: int
    blocked_count: int
    grounding_checks: list[GroundingCheckResult]


def audit_policy_and_build_brief(
    policy: PolicyRequest,
    solver_status: str,
    total_spend_dollar: float,
    total_risk_retired_dollar: float,
    binding_constraints: list[str],
    carbon_tco2e: float | None = None,
) -> FormulationAuditReport:
    """Audit policy feasibility before solving and generate a grounded executive brief."""
    errors: list[str] = []
    warnings: list[str] = []

    share_sum = sum(policy.min_sector_shares.values())
    if share_sum > 1.0 + 1e-6:
        errors.append(
            f"Minimum sector shares sum to {share_sum:.1%} (> 100%). Reduce equity floors."
        )
    elif share_sum > 0.85:
        warnings.append(
            f"Minimum sector shares consume {share_sum:.1%} of total spend, leaving little flexibility."
        )

    if policy.mandatory_projects_cost_dollar > policy.annual_budget_dollar:
        errors.append(
            f"Mandatory projects (${policy.mandatory_projects_cost_dollar:,.0f}) exceed "
            f"annual budget (${policy.annual_budget_dollar:,.0f})."
        )

    if (
        carbon_tco2e is not None
        and policy.max_carbon_tco2e is not None
        and carbon_tco2e > policy.max_carbon_tco2e + 1e-6
    ):
        warnings.append(
            f"Lifecycle carbon ({carbon_tco2e:,.1f} tCO₂e) exceeds policy cap "
            f"({policy.max_carbon_tco2e:,.1f} tCO₂e)."
        )

    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    bcr = (total_risk_retired_dollar / total_spend_dollar) if total_spend_dollar > 0 else 0.0
    headroom = policy.annual_budget_dollar - total_spend_dollar
    binding_str = ", ".join(binding_constraints) if binding_constraints else "None reported"
    carbon_line = (
        f"- **Lifecycle Carbon:** `{carbon_tco2e:,.1f} tCO₂e`"
        + (
            f" (Cap: `{policy.max_carbon_tco2e:,.1f} tCO₂e`)"
            if policy.max_carbon_tco2e is not None
            else ""
        )
        if carbon_tco2e is not None
        else "- **Lifecycle Carbon:** Not evaluated in this run"
    )

    brief = (
        f"### Executive Scenario Brief: {policy.scenario_name}\n"
        f"*Generated: {ts} | Solver Status: `{solver_status}`*\n\n"
        f"- **Total Capital Spend:** `${total_spend_dollar:,.0f}` "
        f"(Headroom: `${headroom:,.0f}` vs. budget `${policy.annual_budget_dollar:,.0f}`)\n"
        f"- **Discounted Risk Retired:** `${total_risk_retired_dollar:,.0f}` "
        f"(Portfolio BCR: `{bcr:.2f}x`)\n"
        f"{carbon_line}\n"
        f"- **Binding Constraints:** {binding_str}\n"
    )
    if errors:
        brief += "\n**Pre-Solve Blocking Errors:**\n" + "\n".join(f"- {e}" for e in errors) + "\n"
    if warnings:
        brief += "\n**Reviewer Warnings:**\n" + "\n".join(f"- {w}" for w in warnings) + "\n"

    return FormulationAuditReport(
        scenario_name=policy.scenario_name,
        is_valid_pre_solve=len(errors) == 0,
        warnings=warnings,
        blocking_errors=errors,
        executive_brief_md=brief,
    )


def verify_brief_numeric_grounding(
    draft_label: str,
    draft_text: str,
    verified_numbers: list[float],
    rel_tol: float = 0.005,
) -> GroundingCheckResult:
    """Verify every currency/numeric token cited in an LLM-drafted brief matches solver output."""
    tokens = re.findall(r"\$([0-9][0-9,]*(?:\.[0-9]+)?)", draft_text)
    cited = [float(t.replace(",", "")) for t in tokens]
    unverified: list[float] = []
    for c in cited:
        ok = any(abs(c - v) <= max(1.0, rel_tol * abs(v)) for v in verified_numbers)
        if not ok:
            unverified.append(c)
    return GroundingCheckResult(
        draft_label=draft_label,
        cited_numbers=cited,
        unverified_numbers=unverified,
        hallucination_detected=len(unverified) > 0,
        passed=len(unverified) == 0,
    )


def audit_policy_scenario_suite(
    annual_budget_dollar: float = 2_000_000.0,
) -> PolicySuiteAuditReport:
    """Recipe 6.11b: Audit 4 representative policy scenarios and test numeric grounding guards."""
    cases = [
        (
            PolicyRequest(
                scenario_name="Balanced Baseline",
                annual_budget_dollar=annual_budget_dollar,
                min_sector_shares={"water": 0.25, "power": 0.20, "transport": 0.15},
                mandatory_projects_cost_dollar=750_000.0,
                max_carbon_tco2e=1_500.0,
            ),
            "optimal",
            1_850_000.0,
            3_620_000.0,
            ["annual_budget", "mandatory_deadlines"],
            1_320.0,
        ),
        (
            PolicyRequest(
                scenario_name="Tight Equity Floor Warning",
                annual_budget_dollar=annual_budget_dollar,
                min_sector_shares={"water": 0.30, "power": 0.25, "transport": 0.20, "building": 0.15},
                mandatory_projects_cost_dollar=900_000.0,
                max_carbon_tco2e=1_200.0,
            ),
            "optimal",
            1_980_000.0,
            3_110_000.0,
            ["sector_equity_floors", "carbon_cap"],
            1_285.0,
        ),
        (
            PolicyRequest(
                scenario_name="Over-Allocated Sector Shares",
                annual_budget_dollar=annual_budget_dollar,
                min_sector_shares={"water": 0.40, "power": 0.35, "transport": 0.35},
                mandatory_projects_cost_dollar=600_000.0,
                max_carbon_tco2e=1_500.0,
            ),
            "infeasible",
            0.0,
            0.0,
            ["sector_equity_floors"],
            None,
        ),
        (
            PolicyRequest(
                scenario_name="Mandatory Mandate Exceeds Cap",
                annual_budget_dollar=annual_budget_dollar,
                min_sector_shares={"water": 0.20, "power": 0.20},
                mandatory_projects_cost_dollar=2_350_000.0,
                max_carbon_tco2e=1_600.0,
            ),
            "infeasible",
            0.0,
            0.0,
            ["mandatory_deadlines", "annual_budget"],
            None,
        ),
    ]
    reports = [
        audit_policy_and_build_brief(pol, st, sp, rk, bc, cb)
        for pol, st, sp, rk, bc, cb in cases
    ]

    verified = [1_850_000.0, 3_620_000.0, 2_000_000.0, 150_000.0]
    g_ok = verify_brief_numeric_grounding(
        "Grounded Brief",
        "Total spend is $1,850,000 against the $2,000,000 budget ($150,000 headroom), retiring $3,620,000 in risk.",
        verified,
    )
    g_bad = verify_brief_numeric_grounding(
        "Hallucinated LLM Draft",
        "Total spend is $1,850,000, retiring $4,950,000 in risk with $320,000 savings.",
        verified,
    )

    return PolicySuiteAuditReport(
        scenarios=reports,
        valid_count=sum(1 for r in reports if r.is_valid_pre_solve),
        blocked_count=sum(1 for r in reports if not r.is_valid_pre_solve),
        grounding_checks=[g_ok, g_bad],
    )
