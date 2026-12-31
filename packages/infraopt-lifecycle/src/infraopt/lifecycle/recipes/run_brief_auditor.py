"""Recipe 6.11: Policy formulation auditor and grounded executive brief generator."""

from datetime import UTC, datetime

from pydantic import BaseModel, Field


class PolicyRequest(BaseModel):
    scenario_name: str
    annual_budget_nzd: float = Field(..., gt=0.0)
    min_sector_shares: dict[str, float] = Field(default_factory=dict)
    mandatory_projects_cost_nzd: float = Field(default=0.0, ge=0.0)
    max_carbon_tco2e: float | None = Field(default=None, ge=0.0)


class FormulationAuditReport(BaseModel):
    scenario_name: str
    is_valid_pre_solve: bool
    warnings: list[str]
    blocking_errors: list[str]
    executive_brief_md: str


def audit_policy_and_build_brief(
    policy: PolicyRequest,
    solver_status: str,
    total_spend_nzd: float,
    total_risk_retired_nzd: float,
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

    if policy.mandatory_projects_cost_nzd > policy.annual_budget_nzd:
        errors.append(
            f"Mandatory projects (NZD {policy.mandatory_projects_cost_nzd:,.0f}) exceed "
            f"annual budget (NZD {policy.annual_budget_nzd:,.0f})."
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
    bcr = (total_risk_retired_nzd / total_spend_nzd) if total_spend_nzd > 0 else 0.0
    headroom = policy.annual_budget_nzd - total_spend_nzd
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
        f"- **Total Capital Spend:** `NZD {total_spend_nzd:,.0f}` "
        f"(Headroom: `NZD {headroom:,.0f}` vs. budget `NZD {policy.annual_budget_nzd:,.0f}`)\n"
        f"- **Discounted Risk Retired:** `NZD {total_risk_retired_nzd:,.0f}` "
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
