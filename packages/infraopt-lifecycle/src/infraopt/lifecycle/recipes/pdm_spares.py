"""Recipe 6.6 & 6.6b: Predictive maintenance (PdM) RUL trigger, critical-spares Newsvendor & sweeps."""

import pandas as pd
from pydantic import BaseModel
from scipy.stats import norm, poisson


class SparePartPlan(BaseModel):
    sku_id: str
    expected_lead_demand: float
    critical_fractile: float
    optimal_stock_qty: int
    service_level_pct: float
    annual_holding_cost_dollar: float


class PdMInterventionResult(BaseModel):
    asset_id: str
    rul_mean_days: float
    rul_std_days: float
    optimal_trigger_lead_days: float
    failure_prob_at_trigger: float
    expected_intervention_cost_dollar: float


class PdMSparesResult(BaseModel):
    status: str
    total_holding_cost_dollar_yr: float
    total_expected_pdm_cost_dollar: float
    spare_plans: list[SparePartPlan]
    pdm_interventions: list[PdMInterventionResult]


class SensorUncertaintyPoint(BaseModel):
    rul_std_days: float
    optimal_trigger_lead_days: float
    expected_intervention_cost_dollar: float
    failure_prob_at_trigger: float


class ServiceFrontierPoint(BaseModel):
    stockout_multiplier: float
    total_stock_qty: int
    total_holding_cost_dollar_yr: float
    avg_service_level_pct: float


class PdMSensitivityReport(BaseModel):
    base_result: PdMSparesResult
    focus_asset_id: str
    uncertainty_sweep: list[SensorUncertaintyPoint]
    service_frontier: list[ServiceFrontierPoint]


def optimize_critical_spares(skus_df: pd.DataFrame) -> list[SparePartPlan]:
    """Compute optimal discrete critical-spares stock levels using Poisson Newsvendor fractile."""
    plans: list[SparePartPlan] = []
    for r in skus_df.itertuples(index=False):
        sku = str(r.sku_id)
        lam_yr = float(r.annual_failure_rate)
        lead_yr = float(r.lead_time_days) / 365.0
        holding_cost = float(r.holding_cost_dollar_yr)
        stockout_cost = float(r.stockout_penalty_dollar)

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
                annual_holding_cost_dollar=round(s_opt * holding_cost, 2),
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
        c_plan = float(r.planned_cost_dollar)
        c_fail = float(r.failure_cost_dollar)
        c_early = float(r.early_loss_dollar_per_day)

        best_tau = 0.0
        best_cost = float("inf")
        best_pfail = 0.0
        for tau in range(0, max_lead_days + 1):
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
                expected_intervention_cost_dollar=round(best_cost, 2),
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
        total_holding_cost_dollar_yr=round(sum(p.annual_holding_cost_dollar for p in spare_plans), 2),
        total_expected_pdm_cost_dollar=round(
            sum(p.expected_intervention_cost_dollar for p in pdm_plans), 2
        ),
        spare_plans=spare_plans,
        pdm_interventions=pdm_plans,
    )


def sweep_pdm_uncertainty_and_spares_service(
    assets_df: pd.DataFrame,
    skus_df: pd.DataFrame,
    std_values_days: tuple[float, ...] = (4.0, 8.0, 12.0, 18.0, 24.0, 32.0),
    stockout_multipliers: tuple[float, ...] = (0.2, 0.5, 1.0, 2.0, 4.0, 8.0),
    max_lead_days: int = 90,
) -> PdMSensitivityReport:
    """Recipe 6.6b: Value better RUL sensors (sigma sweep) and map spares holding vs. service level."""
    base = solve_pdm_and_spares(assets_df, skus_df, max_lead_days=max_lead_days)
    focus_row = assets_df.iloc[[0]].copy()
    focus_id = str(focus_row["asset_id"].iloc[0])

    unc_sweep: list[SensorUncertaintyPoint] = []
    for sd in std_values_days:
        mod = focus_row.copy()
        mod["rul_std_days"] = float(sd)
        res = optimize_pdm_intervention_window(mod, max_lead_days=max_lead_days)[0]
        unc_sweep.append(
            SensorUncertaintyPoint(
                rul_std_days=round(float(sd), 1),
                optimal_trigger_lead_days=res.optimal_trigger_lead_days,
                expected_intervention_cost_dollar=res.expected_intervention_cost_dollar,
                failure_prob_at_trigger=res.failure_prob_at_trigger,
            )
        )

    svc_frontier: list[ServiceFrontierPoint] = []
    for m in stockout_multipliers:
        s_mod = skus_df.copy()
        s_mod["stockout_penalty_dollar"] = s_mod["stockout_penalty_dollar"] * float(m)
        plans = optimize_critical_spares(s_mod)
        svc_frontier.append(
            ServiceFrontierPoint(
                stockout_multiplier=round(float(m), 2),
                total_stock_qty=sum(p.optimal_stock_qty for p in plans),
                total_holding_cost_dollar_yr=round(sum(p.annual_holding_cost_dollar for p in plans), 2),
                avg_service_level_pct=round(sum(p.service_level_pct for p in plans) / len(plans), 2),
            )
        )

    return PdMSensitivityReport(
        base_result=base,
        focus_asset_id=focus_id,
        uncertainty_sweep=unc_sweep,
        service_frontier=svc_frontier,
    )
