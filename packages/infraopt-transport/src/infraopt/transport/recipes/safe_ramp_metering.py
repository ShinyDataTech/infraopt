"""Recipe 2.12: Convex QP safety projection shield for adaptive ramp metering."""

import numpy as np
from pydantic import BaseModel
from scipy.optimize import minimize


class RampShieldResult(BaseModel):
    status: str
    raw_rates_vph: list[float]
    safe_rates_vph: list[float]
    total_inflow_vph: float
    bottleneck_cap_vph: float
    intervention_norm_vph: float
    was_modified: bool


def project_safe_ramp_metering(
    raw_rates_vph: list[float],
    min_rates_vph: list[float],
    max_rates_vph: list[float],
    mainline_upstream_vph: float,
    bottleneck_cap_vph: float,
    tol: float = 1e-3,
) -> RampShieldResult:
    """Project an arbitrary RL/ML ramp-metering proposal onto the nearest safe plan."""
    r_raw = np.asarray(raw_rates_vph, dtype=float)
    lb = np.asarray(min_rates_vph, dtype=float)
    ub = np.asarray(max_rates_vph, dtype=float)
    max_ramp_sum = max(0.0, float(bottleneck_cap_vph) - float(mainline_upstream_vph))

    if float(np.sum(lb)) > max_ramp_sum + tol:
        return RampShieldResult(
            status="infeasible_min_rates",
            raw_rates_vph=[round(float(v), 1) for v in r_raw],
            safe_rates_vph=[],
            total_inflow_vph=round(float(mainline_upstream_vph), 1),
            bottleneck_cap_vph=round(float(bottleneck_cap_vph), 1),
            intervention_norm_vph=0.0,
            was_modified=False,
        )

    if (
        np.all(r_raw >= lb - tol)
        and np.all(r_raw <= ub + tol)
        and float(np.sum(r_raw)) <= max_ramp_sum + tol
    ):
        return RampShieldResult(
            status="pass_through",
            raw_rates_vph=[round(float(v), 1) for v in r_raw],
            safe_rates_vph=[round(float(v), 1) for v in r_raw],
            total_inflow_vph=round(float(mainline_upstream_vph + np.sum(r_raw)), 1),
            bottleneck_cap_vph=round(float(bottleneck_cap_vph), 1),
            intervention_norm_vph=0.0,
            was_modified=False,
        )

    bounds = list(zip(lb.tolist(), ub.tolist(), strict=True))

    def objective(r: np.ndarray) -> float:
        d = r - r_raw
        return 0.5 * float(np.dot(d, d))

    def gradient(r: np.ndarray) -> np.ndarray:
        return r - r_raw

    constraints = {
        "type": "ineq",
        "fun": lambda r: max_ramp_sum - float(np.sum(r)),
        "jac": lambda r: -np.ones_like(r),
    }

    x0 = np.clip(r_raw, lb, ub)
    res = minimize(
        objective, x0, jac=gradient, method="SLSQP", bounds=bounds, constraints=constraints
    )
    r_safe = np.clip(res.x, lb, ub)
    norm = float(np.linalg.norm(r_safe - r_raw))

    return RampShieldResult(
        status="projected" if res.success else str(res.message),
        raw_rates_vph=[round(float(v), 1) for v in r_raw],
        safe_rates_vph=[round(float(v), 1) for v in r_safe],
        total_inflow_vph=round(float(mainline_upstream_vph + np.sum(r_safe)), 1),
        bottleneck_cap_vph=round(float(bottleneck_cap_vph), 1),
        intervention_norm_vph=round(norm, 2),
        was_modified=norm > tol,
    )
