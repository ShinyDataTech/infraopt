"""Recipe 3.8: Stormwater detention basin and orifice outlet sizing NLP (SciPy SLSQP)."""

import math

import numpy as np
from pydantic import BaseModel
from scipy.optimize import minimize


class DetentionSizingResult(BaseModel):
    status: str
    basin_area_m2: float
    orifice_area_m2: float
    max_depth_m: float
    max_storage_m3: float
    peak_inflow_m3s: float
    peak_outflow_m3s: float
    estimated_cost_nzd: float
    outflow_hydrograph_m3s: list[float]
    storage_m3: list[float]


def _route_hydrograph(
    inflow_m3s: np.ndarray,
    dt_s: float,
    basin_area_m2: float,
    orifice_area_m2: float,
    cd: float = 0.62,
    g: float = 9.81,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(inflow_m3s)
    storage = np.zeros(n, dtype=float)
    outflow = np.zeros(n, dtype=float)
    depth = np.zeros(n, dtype=float)
    area = max(basin_area_m2, 1.0)

    for t in range(n - 1):
        h = storage[t] / area
        q_out = cd * orifice_area_m2 * math.sqrt(2.0 * g * max(h, 0.0))
        outflow[t] = q_out
        depth[t] = h
        storage[t + 1] = max(0.0, storage[t] + (inflow_m3s[t] - q_out) * dt_s)

    h_last = storage[-1] / area
    depth[-1] = h_last
    outflow[-1] = cd * orifice_area_m2 * math.sqrt(2.0 * g * max(h_last, 0.0))
    return storage, outflow, depth


def solve_detention_basin_sizing(
    inflow_m3s: list[float],
    dt_min: float = 5.0,
    max_outflow_cap_m3s: float = 1.5,
    max_depth_m: float = 2.5,
    land_cost_per_m2_nzd: float = 220.0,
    excavation_cost_per_m3_nzd: float = 45.0,
    cd: float = 0.62,
) -> DetentionSizingResult:
    """Optimize basin footprint area and orifice area to minimize cost under flood caps."""
    q_in = np.asarray(inflow_m3s, dtype=float)
    dt_s = dt_min * 60.0

    def objective(x: np.ndarray) -> float:
        storage, _, _ = _route_hydrograph(q_in, dt_s, float(x[0]), float(x[1]), cd=cd)
        return land_cost_per_m2_nzd * float(x[0]) + excavation_cost_per_m3_nzd * float(
            np.max(storage)
        )

    def con_outflow(x: np.ndarray) -> float:
        _, outflow, _ = _route_hydrograph(q_in, dt_s, float(x[0]), float(x[1]), cd=cd)
        return max_outflow_cap_m3s - float(np.max(outflow))

    def con_depth(x: np.ndarray) -> float:
        _, _, depth = _route_hydrograph(q_in, dt_s, float(x[0]), float(x[1]), cd=cd)
        return max_depth_m - float(np.max(depth))

    x0 = np.array([2500.0, 0.35], dtype=float)
    bounds = [(100.0, 50_000.0), (0.02, 5.0)]
    constraints = [
        {"type": "ineq", "fun": con_outflow},
        {"type": "ineq", "fun": con_depth},
    ]

    res = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints)
    a_b, a_o = float(res.x[0]), float(res.x[1])
    storage, outflow, depth = _route_hydrograph(q_in, dt_s, a_b, a_o, cd=cd)
    max_s = float(np.max(storage))
    max_d = float(np.max(depth))
    est_cost = land_cost_per_m2_nzd * a_b + excavation_cost_per_m3_nzd * max_s

    return DetentionSizingResult(
        status="optimal" if res.success else str(res.message),
        basin_area_m2=round(a_b, 1),
        orifice_area_m2=round(a_o, 4),
        max_depth_m=round(max_d, 2),
        max_storage_m3=round(max_s, 1),
        peak_inflow_m3s=round(float(np.max(q_in)), 3),
        peak_outflow_m3s=round(float(np.max(outflow)), 3),
        estimated_cost_nzd=round(est_cost, 2),
        outflow_hydrograph_m3s=[round(float(v), 3) for v in outflow],
        storage_m3=[round(float(v), 1) for v in storage],
    )
