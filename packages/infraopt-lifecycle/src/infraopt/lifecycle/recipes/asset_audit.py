"""Recipe 6.1: ISO 55000 cross-sector asset register audit and criticality scorer."""

import pandas as pd
from pydantic import BaseModel


class AssetRiskSummary(BaseModel):
    asset_id: str
    sector: str
    age_yr: int
    remaining_life_yr: int
    condition_state: int
    cof_score: float
    risk_score: float
    risk_tier: str


class AssetRegisterAuditReport(BaseModel):
    total_assets: int
    total_replacement_value_nzd: float
    sector_counts: dict[str, int]
    tier_counts: dict[str, int]
    duplicate_ids: list[str]
    invalid_records: list[str]
    passed: bool
    issues: list[str]
    scored_assets: list[AssetRiskSummary]


def audit_and_score_asset_register(
    assets_df: pd.DataFrame,
    current_year: int = 2026,
) -> AssetRegisterAuditReport:
    """Validate an ISO 55000 cross-sector asset register and compute standardized risk scores."""
    issues: list[str] = []
    invalid_records: list[str] = []
    valid_sectors = {"transport", "water", "power", "building"}

    id_series = assets_df["asset_id"].astype(str)
    dup_ids = sorted(id_series[id_series.duplicated()].unique().tolist())
    if dup_ids:
        issues.append(f"Duplicate asset_id(s) detected: {dup_ids[:5]}")

    sector_counts: dict[str, int] = {}
    tier_counts: dict[str, int] = {"low": 0, "medium": 0, "high": 0, "critical": 0}
    total_rep_val = 0.0
    scored: list[AssetRiskSummary] = []

    for r in assets_df.itertuples(index=False):
        aid = str(r.asset_id)
        sec = str(r.sector).strip().lower()
        if sec not in valid_sectors:
            invalid_records.append(f"{aid}: unknown sector '{sec}'")
            continue

        inst_yr = int(r.install_year)
        exp_life = int(r.expected_life_yr)
        rep_cost = float(r.replacement_cost_nzd)
        cond = int(r.condition_state)
        cof = float(r.cof_score)

        if inst_yr > current_year or exp_life <= 0:
            invalid_records.append(f"{aid}: invalid install_year/expected_life")
            continue
        if rep_cost <= 0.0:
            invalid_records.append(f"{aid}: non-positive replacement cost")
            continue
        if not (1 <= cond <= 5):
            invalid_records.append(f"{aid}: condition_state ({cond}) outside 1..5")
            continue
        if not (1.0 <= cof <= 5.0):
            invalid_records.append(f"{aid}: cof_score ({cof}) outside 1..5")
            continue

        age = current_year - inst_yr
        rem_life = exp_life - age
        age_ratio = min(1.5, max(0.0, age / exp_life))
        lof = min(5.0, max(1.0, 0.6 * cond + 0.4 * (1.0 + 2.67 * age_ratio)))
        risk = round(lof * cof, 2)

        if risk >= 18.0:
            tier = "critical"
        elif risk >= 12.0:
            tier = "high"
        elif risk >= 6.0:
            tier = "medium"
        else:
            tier = "low"

        sector_counts[sec] = sector_counts.get(sec, 0) + 1
        tier_counts[tier] += 1
        total_rep_val += rep_cost

        scored.append(
            AssetRiskSummary(
                asset_id=aid,
                sector=sec,
                age_yr=age,
                remaining_life_yr=rem_life,
                condition_state=cond,
                cof_score=round(cof, 2),
                risk_score=risk,
                risk_tier=tier,
            )
        )

    if invalid_records:
        issues.append(f"{len(invalid_records)} record(s) failed validation checks.")

    return AssetRegisterAuditReport(
        total_assets=len(scored),
        total_replacement_value_nzd=round(total_rep_val, 2),
        sector_counts=sector_counts,
        tier_counts=tier_counts,
        duplicate_ids=dup_ids,
        invalid_records=invalid_records,
        passed=len(issues) == 0,
        issues=issues,
        scored_assets=sorted(scored, key=lambda x: x.risk_score, reverse=True),
    )
