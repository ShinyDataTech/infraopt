"""Recipe 3.12: Convex QP pressure-safe projection shield for AI pump/valve control."""

import numpy as np
from pydantic import BaseModel
from scipy.optimize import minimize


class PressureShieldResult(BaseModel):
    status: str
    raw_flows_m3h: list[float]
    safe_flows_m3h: list[float]
    total_flow_m3h: float
    min_required_m3h: float
    max_allowed_m3h: float
    intervention_norm_m3h: float
    was_modified: bool


def project_safe_pump_flows(
    raw_flows_m3h: list[float],
    min_flows_m3h: list[float],
    max_flows_m3h: list[float],
    station_min_total_m3h: float,
    station_max_total_m3h: float,
    tol: float = 1e-3,
) -> PressureShieldResult:
    """Project an arbitrary RL/ML pump-flow proposal onto the nearest pressure-safe plan."""
    q_raw = np.asarray(raw_flows_m3h, dtype=float)
    lb = np.asarray(min_flows_m3h, dtype=float)
    ub = np.asarray(max_flows_m3h, dtype=float)
    raw_sum = float(np.sum(q_raw))

    if float(np.sum(ub)) < station_min_total_m3h - tol or float(np.sum(lb)) > station_max_total_m3h + tol:
        return PressureShieldResult(
            status="infeasible_bounds",
            raw_flows_m3h=[round(float(v), 2) for v in q_raw],
            safe_flows_m3h=[],
            total_flow_m3h=0.0,
            min_required_m3h=round(float(station_min_total_m3h), 2),
            max_allowed_m3h=round(float(station_max_total_m3h), 2),
            intervention_norm_m3h=0.0,
            was_modified=False,
        )

    if (
        np.all(q_raw >= lb - tol)
        and np.all(q_raw <= ub + tol)
        and station_min_total_m3h - tol <= raw_sum <= station_max_total_m3h + tol
    ):
        return PressureShieldResult(
            status="pass_through",
            raw_flows_m3h=[round(float(v), 2) for v in q_raw],
            safe_flows_m3h=[round(float(v), 2) for v in q_raw],
            total_flow_m3h=round(raw_sum, 2),
            min_required_m3h=round(float(station_min_total_m3h), 2),
            max_allowed_m3h=round(float(station_max_total_m3h), 2),
            intervention_norm_m3h=0.0,
            was_modified=False,
        )

    bounds = list(zip(lb.tolist(), ub.tolist(), strict=True))

    def objective(q: np.ndarray) -> float:
        d = q - q_raw
        return 0.5 * float(np.dot(d, d))

    def gradient(q: np.ndarray) -> np.ndarray:
        return q - q_raw

    constraints = [
        {
            "type": "ineq",
            "fun": lambda q: float(np.sum(q)) - float(station_min_total_m3h),
            "jac": lambda q: np.ones_like(q),
        },
        {
            "type": "ineq",
            "fun": lambda q: float(station_max_total_m3h) - float(np.sum(q)),
            "jac": lambda q: -np.ones_like(q),
        },
    ]

    x0 = np.clip(q_raw, lb, ub)
    res = minimize(
        objective, x0, jac=gradient, method="SLSQP", bounds=bounds, constraints=constraints
    )
    q_safe = np.clip(res.x, lb, ub)
    norm = float(np.linalg.norm(q_safe - q_raw))

    return PressureShieldResult(
        status="projected" if res.success else str(res.message),
        raw_flows_m3h=[round(float(v), 2) for v in q_raw],
        safe_flows_m3h=[round(float(v), 2) for v in q_safe],
        total_flow_m3h=round(float(np.sum(q_safe)), 2),
        min_required_m3h=round(float(station_min_total_m3h), 2),
        max_allowed_m3h=round(float(station_max_total_m3h), 2),
        intervention_norm_m3h=round(norm, 2),
        was_modified=norm > tol,
    )
