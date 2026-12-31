"""Recipe 6.6: Predictive maintenance (PdM) RUL trigger & critical-spares Newsvendor optimizer."""

import pandas as pd
from pydantic import BaseModel
from scipy.stats import norm, poisson


class SparePartPlan(BaseModel):
    sku_id: str
    expected_lead_demand: float
    critical_fractile: float
    optimal_stock_qty: int
    service_level_pct: float
    annual_holding_cost_nzd: float


class PdMInterventionResult(BaseModel):
    asset_id: str
    rul_mean_days: float
    rul_std_days: float
    optimal_trigger_lead_days: float
    failure_prob_at_trigger: float
    expected_intervention_cost_nzd: float


class PdMSparesResult(BaseModel):
    status: str
    total_holding_cost_nzd_yr: float
    total_expected_pdm_cost_nzd: float
    spare_plans: list[SparePartPlan]
    pdm_interventions: list[PdMInterventionResult]


def optimize_critical_spares(skus_df: pd.DataFrame) -> list[SparePartPlan]:
    """Compute optimal discrete critical-spares stock levels using Poisson Newsvendor fractile."""
    plans: list[SparePartPlan] = []
    for r in skus_df.itertuples(index=False):
        sku = str(r.sku_id)
        lam_yr = float(r.annual_failure_rate)
        lead_yr = float(r.lead_time_days) / 365.0
        holding_cost = float(r.holding_cost_nzd_yr)
        stockout_cost = float(r.stockout_penalty_nzd)

        mu = max(1e-4, lam_yr * lead_yr)
        fractile = stockout_cost / (stockout_cost + holding_cost)
        s_opt = int(poisson.ppf(fractile, mu))
        svc_pct = float(poisson.cdf(s_opt, mu)) * 100.0
        plans.append(
            SparePartPlan(
                sku_id=sku,
                expected_lead_demand=round(mu, 3),
                critical_fractile=round(fractile, 4),
                optimal_stock_qty=s_opt,
                service_level_pct=round(svc_pct, 2),
                annual_holding_cost_nzd=round(s_opt * holding_cost, 2),
            )
        )
    return plans


def optimize_pdm_intervention_window(
    assets_df: pd.DataFrame,
    max_lead_days: int = 60,
) -> list[PdMInterventionResult]:
    """Find optimal planned-intervention lead time (days before mean RUL) minimizing expected cost."""
    results: list[PdMInterventionResult] = []
    for r in assets_df.itertuples(index=False):
        aid = str(r.asset_id)
        mu = float(r.rul_mean_days)
        sigma = max(1e-3, float(r.rul_std_days))
        c_plan = float(r.planned_cost_nzd)
        c_fail = float(r.failure_cost_nzd)
        c_early = float(r.early_loss_nzd_per_day)

        best_tau = 0.0
        best_cost = float("inf")
        best_pfail = 0.0
        for tau in range(0, max_lead_days + 1):
            # Intervening at age (mu - tau); failure occurs if true RUL < mu - tau
            p_fail = float(norm.cdf(mu - tau, loc=mu, scale=sigma))
            exp_cost = c_plan + (c_fail - c_plan) * p_fail + c_early * tau
            if exp_cost < best_cost:
                best_cost = exp_cost
                best_tau = float(tau)
                best_pfail = p_fail

        results.append(
            PdMInterventionResult(
                asset_id=aid,
                rul_mean_days=round(mu, 1),
                rul_std_days=round(sigma, 1),
                optimal_trigger_lead_days=round(best_tau, 1),
                failure_prob_at_trigger=round(best_pfail, 4),
                expected_intervention_cost_nzd=round(best_cost, 2),
            )
        )
    return results


def solve_pdm_and_spares(
    assets_df: pd.DataFrame,
    skus_df: pd.DataFrame,
    max_lead_days: int = 60,
) -> PdMSparesResult:
    """Run unified predictive maintenance trigger timing and critical-spares optimization."""
    spare_plans = optimize_critical_spares(skus_df)
    pdm_plans = optimize_pdm_intervention_window(assets_df, max_lead_days=max_lead_days)
    return PdMSparesResult(
        status="optimal",
        total_holding_cost_nzd_yr=round(sum(p.annual_holding_cost_nzd for p in spare_plans), 2),
        total_expected_pdm_cost_nzd=round(
            sum(p.expected_intervention_cost_nzd for p in pdm_plans), 2
        ),
        spare_plans=spare_plans,
        pdm_interventions=pdm_plans,
    )
