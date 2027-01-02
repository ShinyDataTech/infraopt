"""Recipe 6.1 & 6.1b: ISO 55000 cross-sector asset register audit, quality diff & renewal wave."""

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
    total_replacement_value_dollar: float
    sector_counts: dict[str, int]
    tier_counts: dict[str, int]
    duplicate_ids: list[str]
    invalid_records: list[str]
    passed: bool
    issues: list[str]
    scored_assets: list[AssetRiskSummary]


class SectorBacklogSummary(BaseModel):
    sector: str
    asset_count: int
    total_replacement_value_dollar: float
    avg_condition_state: float
    overdue_value_dollar: float
    critical_or_high_value_dollar: float


class RenewalWavePoint(BaseModel):
    year: int
    due_count: int
    due_value_dollar: float


class RegisterQualityAndBacklogReport(BaseModel):
    clean_audit: AssetRegisterAuditReport
    dirty_audit: AssetRegisterAuditReport
    records_recovered: int
    value_recovered_dollar: float
    sector_backlog: list[SectorBacklogSummary]
    renewal_wave_10yr: list[RenewalWavePoint]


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

        try:
            inst_yr = int(r.install_year)
            exp_life = int(r.expected_life_yr)
            rep_cost = float(r.replacement_cost_dollar)
            cond = int(r.condition_state)
            cof = float(r.cof_score)
        except (TypeError, ValueError):
            invalid_records.append(f"{aid}: non-numeric attribute")
            continue

        if pd.isna(r.install_year) or pd.isna(r.expected_life_yr) or pd.isna(r.replacement_cost_dollar):
            invalid_records.append(f"{aid}: missing required numeric field")
            continue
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
        total_replacement_value_dollar=round(total_rep_val, 2),
        sector_counts=sector_counts,
        tier_counts=tier_counts,
        duplicate_ids=dup_ids,
        invalid_records=invalid_records,
        passed=len(issues) == 0,
        issues=issues,
        scored_assets=sorted(scored, key=lambda x: x.risk_score, reverse=True),
    )


def compare_register_quality_and_backlog(
    assets_df: pd.DataFrame,
    current_year: int = 2026,
    horizon_years: int = 10,
) -> RegisterQualityAndBacklogReport:
    """Recipe 6.1b: Quantify dirty-vs-clean register errors, sector backlog & 10-year renewal wave."""
    clean_audit = audit_and_score_asset_register(assets_df, current_year=current_year)

    # Create a controlled corrupted snapshot mimicking common municipal CSV ingestion defects
    dirty = assets_df.copy().reset_index(drop=True)
    if len(dirty) >= 4:
        dirty.loc[0, "condition_state"] = 6
        dirty.loc[1, "install_year"] = current_year + 3
        dirty.loc[2, "replacement_cost_dollar"] = -150_000.0
        dirty.loc[3, "sector"] = "telecom"
        dup_row = dirty.iloc[[4 % len(dirty)]].copy()
        dirty = pd.concat([dirty, dup_row], ignore_index=True)

    dirty_audit = audit_and_score_asset_register(dirty, current_year=current_year)
    recovered_n = max(0, clean_audit.total_assets - dirty_audit.total_assets)
    recovered_val = max(
        0.0, clean_audit.total_replacement_value_dollar - dirty_audit.total_replacement_value_dollar
    )

    cost_lookup = {
        str(r.asset_id): float(r.replacement_cost_dollar) for r in assets_df.itertuples(index=False)
    }
    scored_df = pd.DataFrame([a.model_dump() for a in clean_audit.scored_assets])
    scored_df["replacement_cost_dollar"] = scored_df["asset_id"].map(cost_lookup)

    sector_backlog: list[SectorBacklogSummary] = []
    for sec, grp in scored_df.groupby("sector", sort=True):
        overdue = float(grp.loc[grp["remaining_life_yr"] <= 0, "replacement_cost_dollar"].sum())
        ch_val = float(
            grp.loc[grp["risk_tier"].isin(["critical", "high"]), "replacement_cost_dollar"].sum()
        )
        sector_backlog.append(
            SectorBacklogSummary(
                sector=str(sec),
                asset_count=int(len(grp)),
                total_replacement_value_dollar=round(float(grp["replacement_cost_dollar"].sum()), 2),
                avg_condition_state=round(float(grp["condition_state"].mean()), 2),
                overdue_value_dollar=round(overdue, 2),
                critical_or_high_value_dollar=round(ch_val, 2),
            )
        )

    wave: list[RenewalWavePoint] = []
    for yr in range(current_year, current_year + horizon_years):
        offset = yr - current_year
        if offset == 0:
            sub = scored_df[scored_df["remaining_life_yr"] <= 0]
        else:
            sub = scored_df[scored_df["remaining_life_yr"] == offset]
        wave.append(
            RenewalWavePoint(
                year=yr,
                due_count=int(len(sub)),
                due_value_dollar=round(float(sub["replacement_cost_dollar"].sum()), 2),
            )
        )

    return RegisterQualityAndBacklogReport(
        clean_audit=clean_audit,
        dirty_audit=dirty_audit,
        records_recovered=recovered_n,
        value_recovered_dollar=round(recovered_val, 2),
        sector_backlog=sector_backlog,
        renewal_wave_10yr=wave,
    )
