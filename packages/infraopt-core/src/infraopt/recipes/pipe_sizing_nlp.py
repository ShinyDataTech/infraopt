"""Recipe 8.1: Smooth convex continuous pipe sizing NLP (CapEx + Hazen-Williams OpEx)."""

import numpy as np
import pandas as pd
from pydantic import BaseModel
from scipy.optimize import minimize


class PipeSizingResult(BaseModel):
    status: str
    total_annual_cost: float
    capex_annual: float
    opex_annual: float
    diameters_m: dict[str, float]
    velocities_ms: dict[str, float]


def solve_continuous_pipe_sizing(
    pipes_df: pd.DataFrame,
    capex_coeff: float = 950.0,
    capex_exp: float = 1.4,
    opex_per_m_head: float = 12_000.0,
    max_velocity_ms: float = 2.5,
    d_min_m: float = 0.05,
    d_max_m: float = 1.50,
) -> PipeSizingResult:
    """Minimize annualized CapEx + Hazen-Williams pumping OpEx over pipe diameters."""
    ids = pipes_df["pipe_id"].astype(str).tolist()
    L = pipes_df["length_m"].to_numpy(dtype=float)
    Q = pipes_df["flow_m3s"].to_numpy(dtype=float)
    C = pipes_df["hazen_c"].to_numpy(dtype=float)

    if np.any(Q <= 0.0) or np.any(L <= 0.0) or np.any(C <= 0.0):
        raise ValueError("Pipe lengths, flows, and Hazen-Williams C must be strictly positive.")

    v_lb = np.sqrt((4.0 * Q) / (np.pi * max_velocity_ms))
    lb = np.maximum(d_min_m, v_lb)
    ub = np.full_like(lb, d_max_m)
    if np.any(lb > ub):
        return PipeSizingResult(
            status="infeasible",
            total_annual_cost=0.0,
            capex_annual=0.0,
            opex_annual=0.0,
            diameters_m={},
            velocities_ms={},
        )

    bounds = list(zip(lb.tolist(), ub.tolist(), strict=True))
    hf_coeff = 10.67 * L * (Q**1.852) / (C**1.852)

    def objective(D: np.ndarray) -> float:
        capex = np.sum(capex_coeff * L * (D**capex_exp))
        opex = np.sum(opex_per_m_head * hf_coeff / (D**4.87))
        return float(capex + opex)

    def gradient(D: np.ndarray) -> np.ndarray:
        d_cap = capex_coeff * L * capex_exp * (D ** (capex_exp - 1.0))
        d_op = -4.87 * opex_per_m_head * hf_coeff / (D**5.87)
        return d_cap + d_op

    x0 = np.clip((lb + ub) * 0.25, lb, ub)
    res = minimize(objective, x0, jac=gradient, method="L-BFGS-B", bounds=bounds)

    D_opt = res.x
    capex_val = float(np.sum(capex_coeff * L * (D_opt**capex_exp)))
    opex_val = float(np.sum(opex_per_m_head * hf_coeff / (D_opt**4.87)))
    vel = (4.0 * Q) / (np.pi * (D_opt**2))

    return PipeSizingResult(
        status="optimal" if res.success else str(res.message),
        total_annual_cost=round(capex_val + opex_val, 2),
        capex_annual=round(capex_val, 2),
        opex_annual=round(opex_val, 2),
        diameters_m={pid: round(float(d), 4) for pid, d in zip(ids, D_opt, strict=True)},
        velocities_ms={pid: round(float(v), 3) for pid, v in zip(ids, vel, strict=True)},
    )
