"""Recipe 4.12: Convex QP safety projection shield for RL inverter/BESS dispatch."""

import numpy as np
from pydantic import BaseModel
from scipy.optimize import minimize


class GridShieldResult(BaseModel):
    status: str
    raw_dispatch_mw: list[float]
    safe_dispatch_mw: list[float]
    net_power_mw: float
    import_limit_mw: float
    export_limit_mw: float
    intervention_norm_mw: float
    was_modified: bool


def project_safe_grid_dispatch(
    raw_dispatch_mw: list[float],
    min_dispatch_mw: list[float],
    max_dispatch_mw: list[float],
    feeder_import_limit_mw: float,
    feeder_export_limit_mw: float,
    tol: float = 1e-3,
) -> GridShieldResult:
    """Project an arbitrary RL/ML inverter dispatch onto the nearest grid-safe plan."""
    p_raw = np.asarray(raw_dispatch_mw, dtype=float)
    lb = np.asarray(min_dispatch_mw, dtype=float)
    ub = np.asarray(max_dispatch_mw, dtype=float)
    raw_sum = float(np.sum(p_raw))

    if (
        float(np.sum(lb)) > feeder_export_limit_mw + tol
        or float(np.sum(ub)) < -feeder_import_limit_mw - tol
    ):
        return GridShieldResult(
            status="infeasible_bounds",
            raw_dispatch_mw=[round(float(v), 3) for v in p_raw],
            safe_dispatch_mw=[],
            net_power_mw=0.0,
            import_limit_mw=round(float(feeder_import_limit_mw), 2),
            export_limit_mw=round(float(feeder_export_limit_mw), 2),
            intervention_norm_mw=0.0,
            was_modified=False,
        )

    if (
        np.all(p_raw >= lb - tol)
        and np.all(p_raw <= ub + tol)
        and -feeder_import_limit_mw - tol <= raw_sum <= feeder_export_limit_mw + tol
    ):
        return GridShieldResult(
            status="pass_through",
            raw_dispatch_mw=[round(float(v), 3) for v in p_raw],
            safe_dispatch_mw=[round(float(v), 3) for v in p_raw],
            net_power_mw=round(raw_sum, 3),
            import_limit_mw=round(float(feeder_import_limit_mw), 2),
            export_limit_mw=round(float(feeder_export_limit_mw), 2),
            intervention_norm_mw=0.0,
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
            "fun": lambda p: float(feeder_export_limit_mw) - float(np.sum(p)),
            "jac": lambda p: -np.ones_like(p),
        },
        {
            "type": "ineq",
            "fun": lambda p: float(np.sum(p)) + float(feeder_import_limit_mw),
            "jac": lambda p: np.ones_like(p),
        },
    ]

    x0 = np.clip(p_raw, lb, ub)
    res = minimize(
        objective, x0, jac=gradient, method="SLSQP", bounds=bounds, constraints=constraints
    )
    p_safe = np.clip(res.x, lb, ub)
    norm = float(np.linalg.norm(p_safe - p_raw))

    return GridShieldResult(
        status="projected" if res.success else str(res.message),
        raw_dispatch_mw=[round(float(v), 3) for v in p_raw],
        safe_dispatch_mw=[round(float(v), 3) for v in p_safe],
        net_power_mw=round(float(np.sum(p_safe)), 3),
        import_limit_mw=round(float(feeder_import_limit_mw), 2),
        export_limit_mw=round(float(feeder_export_limit_mw), 2),
        intervention_norm_mw=round(norm, 3),
        was_modified=norm > tol,
    )
