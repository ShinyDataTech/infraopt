"""Recipe 6.2: Right-censored 2-parameter Weibull survival MLE."""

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
