"""Recipe 6.2 & 6.2b: Right-censored 2-parameter Weibull survival MLE & censoring bias audit."""

import math

import numpy as np
import pandas as pd
from pydantic import BaseModel
from scipy.optimize import minimize


class WeibullFitResult(BaseModel):
    status: str
    shape_beta: float
    scale_eta_yr: float
    failure_mode: str
    mttf_yr: float
    log_likelihood: float
    conditional_fail_prob_by_age: dict[int, float]


class FleetWeibullComparison(BaseModel):
    fleet_id: str
    n_total: int
    n_failed: int
    n_censored: int
    censored_fit: WeibullFitResult
    naive_failed_only_fit: WeibullFitResult
    mttf_bias_yr: float
    mttf_bias_pct: float
    survival_curve_censored: dict[int, float]
    survival_curve_naive: dict[int, float]


class WeibullMultiFleetReport(BaseModel):
    fleets: list[FleetWeibullComparison]


def fit_weibull_right_censored(
    history_df: pd.DataFrame,
    max_forecast_age_yr: int = 80,
) -> WeibullFitResult:
    """Fit a 2-parameter Weibull model to right-censored engineering failure data via MLE."""
    t = np.maximum(history_df["age_yr"].to_numpy(dtype=float), 1e-3)
    d = history_df["failed"].to_numpy(dtype=float)
    if float(np.sum(d)) < 2.0:
        raise ValueError("Need at least 2 observed failure events to fit a Weibull curve.")

    def neg_log_likelihood(params: np.ndarray) -> float:
        beta = float(params[0])
        eta = float(params[1])
        ratio = np.maximum(t / eta, 1e-12)
        log_h = np.log(beta / eta) + (beta - 1.0) * np.log(ratio)
        cum_h = np.power(ratio, beta)
        return float(-np.sum(d * log_h - cum_h))

    x0 = np.array([2.0, max(2.0, float(np.median(t) * 1.3))], dtype=float)
    bounds = [(0.2, 10.0), (1.0, 250.0)]
    res = minimize(neg_log_likelihood, x0, method="L-BFGS-B", bounds=bounds)
    beta_opt, eta_opt = float(res.x[0]), float(res.x[1])

    if beta_opt < 0.9:
        mode = "infant_mortality"
    elif beta_opt <= 1.1:
        mode = "random_constant_hazard"
    else:
        mode = "wear_out"

    mttf = eta_opt * math.gamma(1.0 + 1.0 / beta_opt)
    cond_probs: dict[int, float] = {}
    for age in range(0, max_forecast_age_yr):
        h_curr = (age / eta_opt) ** beta_opt
        h_next = ((age + 1) / eta_opt) ** beta_opt
        p_fail = 1.0 - math.exp(h_curr - h_next)
        cond_probs[age] = round(min(1.0, max(0.0, p_fail)), 5)

    return WeibullFitResult(
        status="converged" if res.success else str(res.message),
        shape_beta=round(beta_opt, 3),
        scale_eta_yr=round(eta_opt, 2),
        failure_mode=mode,
        mttf_yr=round(mttf, 2),
        log_likelihood=round(-float(res.fun), 2),
        conditional_fail_prob_by_age=cond_probs,
    )


def compare_censored_vs_naive_weibull(
    history_df: pd.DataFrame,
    max_forecast_age_yr: int = 70,
) -> WeibullMultiFleetReport:
    """Recipe 6.2b: Compare right-censored MLE vs. naive failed-only MLE across one or more fleets."""
    if "fleet_id" in history_df.columns:
        groups = [(str(k), g) for k, g in history_df.groupby("fleet_id", sort=True)]
    else:
        groups = [("all_assets", history_df)]

    fleets: list[FleetWeibullComparison] = []
    for fid, gdf in groups:
        cens = fit_weibull_right_censored(gdf, max_forecast_age_yr=max_forecast_age_yr)
        failed_only = gdf[gdf["failed"] == 1]
        naive = fit_weibull_right_censored(failed_only, max_forecast_age_yr=max_forecast_age_yr)
        bias = naive.mttf_yr - cens.mttf_yr
        bias_pct = (bias / cens.mttf_yr * 100.0) if cens.mttf_yr > 0 else 0.0

        surv_c = {
            age: round(math.exp(-((age / cens.scale_eta_yr) ** cens.shape_beta)), 4)
            for age in range(0, max_forecast_age_yr + 1)
        }
        surv_n = {
            age: round(math.exp(-((age / naive.scale_eta_yr) ** naive.shape_beta)), 4)
            for age in range(0, max_forecast_age_yr + 1)
        }
        n_fail = int((gdf["failed"] == 1).sum())
        fleets.append(
            FleetWeibullComparison(
                fleet_id=fid,
                n_total=int(len(gdf)),
                n_failed=n_fail,
                n_censored=int(len(gdf) - n_fail),
                censored_fit=cens,
                naive_failed_only_fit=naive,
                mttf_bias_yr=round(bias, 2),
                mttf_bias_pct=round(bias_pct, 1),
                survival_curve_censored=surv_c,
                survival_curve_naive=surv_n,
            )
        )

    return WeibullMultiFleetReport(fleets=fleets)
