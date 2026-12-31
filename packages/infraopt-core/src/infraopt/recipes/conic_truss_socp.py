"""Recipe 8.2: Convex geometric/conic pipe sizing (CVXPY) and non-convex multi-start demo."""

import cvxpy as cp
import numpy as np
import pandas as pd
from pydantic import BaseModel
from scipy.optimize import minimize


class ConicSizingResult(BaseModel):
    status: str
    is_dcp: bool
    solver_used: str
    total_annual_cost: float
    capex_annual: float
    opex_annual: float
    diameters_m: dict[str, float]
    velocities_ms: dict[str, float]
    head_loss_m: dict[str, float]


def solve_convex_socp_pipe_network(
    pipes_df: pd.DataFrame,
    capex_coeff: float = 950.0,
    capex_exp: float = 1.4,
    opex_per_m_head: float = 12_000.0,
    max_velocity_ms: float = 2.5,
    d_min_m: float = 0.05,
    d_max_m: float = 1.50,
) -> ConicSizingResult:
    """Solve pipe sizing as a strictly convex optimization in log-diameter space (CVXPY DCP).

    Substituting u_i = ln(D_i) converts both D^{1.4} and D^{-4.87} into convex exponentials,
    giving a guaranteed global optimum verified by Disciplined Convex Programming (DCP).
    """
    ids = pipes_df["pipe_id"].astype(str).tolist()
    L = pipes_df["length_m"].to_numpy(dtype=float)
    Q = pipes_df["flow_m3s"].to_numpy(dtype=float)
    C = pipes_df["hazen_c"].to_numpy(dtype=float)

    v_lb = np.sqrt((4.0 * Q) / (np.pi * max_velocity_ms))
    lb = np.maximum(d_min_m, v_lb)
    ub = np.full_like(lb, d_max_m)
    hf_coeff = 10.67 * L * (Q**1.852) / (C**1.852)

    u = cp.Variable(len(ids))
    capex_expr = cp.sum(cp.multiply(capex_coeff * L, cp.exp(capex_exp * u)))
    opex_expr = cp.sum(cp.multiply(opex_per_m_head * hf_coeff, cp.exp(-4.87 * u)))
    prob = cp.Problem(
        cp.Minimize(capex_expr + opex_expr),
        [u >= np.log(lb), u <= np.log(ub)],
    )
    is_dcp = bool(prob.is_dcp())
    prob.solve(solver=cp.CLARABEL)
    solver_used = "CLARABEL"
    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        prob.solve(solver=cp.SCS)
        solver_used = "SCS"

    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        return ConicSizingResult(
            status=str(prob.status),
            is_dcp=is_dcp,
            solver_used=solver_used,
            total_annual_cost=0.0,
            capex_annual=0.0,
            opex_annual=0.0,
            diameters_m={},
            velocities_ms={},
            head_loss_m={},
        )

    D_opt = np.exp(u.value)
    cap_val = float(np.sum(capex_coeff * L * (D_opt**capex_exp)))
    hf_vals = hf_coeff / (D_opt**4.87)
    op_val = float(np.sum(opex_per_m_head * hf_vals))
    vel = (4.0 * Q) / (np.pi * (D_opt**2))

    return ConicSizingResult(
        status="optimal",
        is_dcp=is_dcp,
        solver_used=solver_used,
        total_annual_cost=round(cap_val + op_val, 2),
        capex_annual=round(cap_val, 2),
        opex_annual=round(op_val, 2),
        diameters_m={pid: round(float(d), 4) for pid, d in zip(ids, D_opt, strict=True)},
        velocities_ms={pid: round(float(v), 3) for pid, v in zip(ids, vel, strict=True)},
        head_loss_m={pid: round(float(h), 3) for pid, h in zip(ids, hf_vals, strict=True)},
    )


class MultiStartComparisonResult(BaseModel):
    n_starts: int
    best_x: float
    best_cost: float
    worst_local_cost: float
    n_distinct_optima: int
    runs: list[dict[str, float | bool]]


def demo_nonconvex_multistart(
    n_starts: int = 12,
    seed: int = 42,
) -> MultiStartComparisonResult:
    """Demonstrate local minima traps vs. multi-start global search on a smooth non-convex cost."""

    def nonconvex_cost(x: float) -> float:
        # Models competing surge-tank harmonic resonance zones + quadratic capital cost
        return 0.18 * ((x - 4.2) ** 2) + 2.8 * np.sin(1.45 * x) + 1.1 * np.cos(0.75 * x) + 6.0

    rng = np.random.default_rng(seed)
    starts = np.linspace(0.5, 9.5, n_starts) + rng.uniform(-0.15, 0.15, size=n_starts)
    starts = np.clip(starts, 0.2, 9.8)

    raw_runs: list[tuple[float, float, float]] = []
    for x0 in starts:
        res = minimize(lambda z: nonconvex_cost(float(z[0])), [float(x0)], bounds=[(0.2, 9.8)], method="L-BFGS-B")
        raw_runs.append((float(x0), float(res.x[0]), float(res.fun)))

    best_cost = min(r[2] for r in raw_runs)
    worst_cost = max(r[2] for r in raw_runs)
    best_run = min(raw_runs, key=lambda r: r[2])

    distinct: list[float] = []
    for _, x_end, _ in raw_runs:
        if not any(abs(x_end - d) < 0.15 for d in distinct):
            distinct.append(x_end)

    runs = [
        {
            "x0": round(x0, 3),
            "x_opt": round(x_end, 3),
            "cost": round(f_val, 3),
            "is_global_best": bool(abs(f_val - best_cost) <= 1e-2),
        }
        for x0, x_end, f_val in raw_runs
    ]

    return MultiStartComparisonResult(
        n_starts=n_starts,
        best_x=round(best_run[1], 3),
        best_cost=round(best_cost, 3),
        worst_local_cost=round(worst_cost, 3),
        n_distinct_optima=len(distinct),
        runs=runs,
    )
