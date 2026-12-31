"""Recipe 5.12: Convex QP comfort- and breaker-safe HVAC control projection shield."""

import numpy as np
from pydantic import BaseModel
from scipy.optimize import minimize


class BuildingShieldResult(BaseModel):
    status: str
    raw_hvac_kw: list[float]
    safe_hvac_kw: list[float]
    total_site_kw: float
    switchboard_limit_kw: float
    intervention_norm_kw: float
    was_modified: bool


def project_safe_hvac_control(
    raw_hvac_kw: list[float],
    min_hvac_kw: list[float],
    max_hvac_kw: list[float],
    base_load_kw: float,
    switchboard_limit_kw: float,
    min_total_hvac_floor_kw: float = 0.0,
    tol: float = 1e-3,
) -> BuildingShieldResult:
    """Project an arbitrary RL/ML HVAC dispatch onto the nearest breaker- and comfort-safe plan."""
    p_raw = np.asarray(raw_hvac_kw, dtype=float)
    lb = np.asarray(min_hvac_kw, dtype=float)
    ub = np.asarray(max_hvac_kw, dtype=float)
    max_hvac_sum = max(0.0, float(switchboard_limit_kw) - float(base_load_kw))
    raw_sum = float(np.sum(p_raw))

    if float(np.sum(lb)) > max_hvac_sum + tol or float(np.sum(ub)) < min_total_hvac_floor_kw - tol:
        return BuildingShieldResult(
            status="infeasible_bounds",
            raw_hvac_kw=[round(float(v), 2) for v in p_raw],
            safe_hvac_kw=[],
            total_site_kw=round(float(base_load_kw), 2),
            switchboard_limit_kw=round(float(switchboard_limit_kw), 2),
            intervention_norm_kw=0.0,
            was_modified=False,
        )

    if (
        np.all(p_raw >= lb - tol)
        and np.all(p_raw <= ub + tol)
        and min_total_hvac_floor_kw - tol <= raw_sum <= max_hvac_sum + tol
    ):
        return BuildingShieldResult(
            status="pass_through",
            raw_hvac_kw=[round(float(v), 2) for v in p_raw],
            safe_hvac_kw=[round(float(v), 2) for v in p_raw],
            total_site_kw=round(float(base_load_kw) + raw_sum, 2),
            switchboard_limit_kw=round(float(switchboard_limit_kw), 2),
            intervention_norm_kw=0.0,
            was_modified=False,
        )

    bounds = list(zip(lb.tolist(), ub.tolist(), strict=True))

    def objective(p: np.ndarray) -> float:
        d = p - p_raw
        return 0.5 * float(np.dot(d, d))

    def gradient(p: np.ndarray) -> np.ndarray:
        return p - p_raw

    constraints = [
        {
            "type": "ineq",
            "fun": lambda p: max_hvac_sum - float(np.sum(p)),
            "jac": lambda p: -np.ones_like(p),
        },
        {
            "type": "ineq",
            "fun": lambda p: float(np.sum(p)) - float(min_total_hvac_floor_kw),
            "jac": lambda p: np.ones_like(p),
        },
    ]

    x0 = np.clip(p_raw, lb, ub)
    res = minimize(
        objective, x0, jac=gradient, method="SLSQP", bounds=bounds, constraints=constraints
    )
    p_safe = np.clip(res.x, lb, ub)
    norm = float(np.linalg.norm(p_safe - p_raw))

    return BuildingShieldResult(
        status="projected" if res.success else str(res.message),
        raw_hvac_kw=[round(float(v), 2) for v in p_raw],
        safe_hvac_kw=[round(float(v), 2) for v in p_safe],
        total_site_kw=round(float(base_load_kw) + float(np.sum(p_safe)), 2),
        switchboard_limit_kw=round(float(switchboard_limit_kw), 2),
        intervention_norm_kw=round(norm, 3),
        was_modified=norm > tol,
    )
