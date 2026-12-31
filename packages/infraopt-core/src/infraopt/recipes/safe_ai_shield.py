"""Recipe 12.1: Convex QP safety projection shield for arbitrary ML/RL outputs."""

import numpy as np
from pydantic import BaseModel
from scipy.optimize import minimize


class ShieldResult(BaseModel):
    status: str
    raw_action: list[float]
    safe_action: list[float]
    intervention_norm: float
    was_modified: bool


def project_safe_action(
    raw_action: list[float],
    lower_bounds: list[float],
    upper_bounds: list[float],
    max_total_sum: float,
    tol: float = 1e-4,
) -> ShieldResult:
    """Project an arbitrary ML/RL action onto the nearest physically safe box+sum set."""
    a_raw = np.asarray(raw_action, dtype=float)
    lb = np.asarray(lower_bounds, dtype=float)
    ub = np.asarray(upper_bounds, dtype=float)

    if np.any(lb > ub + tol) or float(np.sum(lb)) > float(max_total_sum) + tol:
        return ShieldResult(
            status="infeasible_bounds",
            raw_action=[round(float(v), 3) for v in a_raw],
            safe_action=[],
            intervention_norm=0.0,
            was_modified=False,
        )

    if (
        np.all(a_raw >= lb - tol)
        and np.all(a_raw <= ub + tol)
        and float(np.sum(a_raw)) <= max_total_sum + tol
    ):
        return ShieldResult(
            status="pass_through",
            raw_action=[round(float(v), 3) for v in a_raw],
            safe_action=[round(float(v), 3) for v in a_raw],
            intervention_norm=0.0,
            was_modified=False,
        )

    bounds = list(zip(lb.tolist(), ub.tolist(), strict=True))

    def objective(a: np.ndarray) -> float:
        diff = a - a_raw
        return 0.5 * float(np.dot(diff, diff))

    def gradient(a: np.ndarray) -> np.ndarray:
        return a - a_raw

    constraints = {
        "type": "ineq",
        "fun": lambda a: float(max_total_sum) - float(np.sum(a)),
        "jac": lambda a: -np.ones_like(a),
    }

    x0 = np.clip(a_raw, lb, ub)
    res = minimize(
        objective,
        x0,
        jac=gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )

    a_safe = np.clip(res.x, lb, ub)
    norm = float(np.linalg.norm(a_safe - a_raw))
    return ShieldResult(
        status="projected" if res.success else str(res.message),
        raw_action=[round(float(v), 3) for v in a_raw],
        safe_action=[round(float(v), 3) for v in a_safe],
        intervention_norm=round(norm, 4),
        was_modified=norm > tol,
    )
