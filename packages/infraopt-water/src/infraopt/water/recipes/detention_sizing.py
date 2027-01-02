"""Recipe 3.8: Stormwater detention basin and orifice sizing NLP (single & multi-storm)."""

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
    estimated_cost_dollar: float
    outflow_hydrograph_m3s: list[float]
    storage_m3: list[float]


class MultiStormDetentionPoint(BaseModel):
    storm_name: str
    peak_inflow_m3s: float
    peak_outflow_m3s: float
    max_depth_m: float
    max_storage_m3: float
    outflow_hydrograph_m3s: list[float]
    storage_m3: list[float]


class MultiStormDetentionResult(BaseModel):
    status: str
    basin_area_m2: float
    orifice_area_m2: float
    governing_depth_m: float
    governing_storage_m3: float
    governing_peak_outflow_m3s: float
    estimated_cost_dollar: float
    storms: list[MultiStormDetentionPoint]


class DetentionCapParetoPoint(BaseModel):
    max_outflow_cap_m3s: float
    status: str
    basin_area_m2: float
    orifice_area_m2: float
    governing_storage_m3: float
    estimated_cost_dollar: float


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
    land_cost_per_m2_dollar: float = 220.0,
    excavation_cost_per_m3_dollar: float = 45.0,
    cd: float = 0.62,
) -> DetentionSizingResult:
    """Optimize basin footprint area and orifice area to minimize cost under flood caps."""
    q_in = np.asarray(inflow_m3s, dtype=float)
    dt_s = dt_min * 60.0

    def objective(x: np.ndarray) -> float:
        storage, _, _ = _route_hydrograph(q_in, dt_s, float(x[0]), float(x[1]), cd=cd)
        return land_cost_per_m2_dollar * float(x[0]) + excavation_cost_per_m3_dollar * float(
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
    est_cost = land_cost_per_m2_dollar * a_b + excavation_cost_per_m3_dollar * max_s

    return DetentionSizingResult(
        status="optimal" if res.success else str(res.message),
        basin_area_m2=round(a_b, 1),
        orifice_area_m2=round(a_o, 4),
        max_depth_m=round(max_d, 2),
        max_storage_m3=round(max_s, 1),
        peak_inflow_m3s=round(float(np.max(q_in)), 3),
        peak_outflow_m3s=round(float(np.max(outflow)), 3),
        estimated_cost_dollar=round(est_cost, 2),
        outflow_hydrograph_m3s=[round(float(v), 3) for v in outflow],
        storage_m3=[round(float(v), 1) for v in storage],
    )


def solve_multi_storm_detention(
    storms_dict: dict[str, list[float]],
    dt_min: float = 5.0,
    max_outflow_cap_m3s: float = 1.6,
    max_depth_m: float = 2.5,
    land_cost_per_m2_dollar: float = 220.0,
    excavation_cost_per_m3_dollar: float = 45.0,
    cd: float = 0.62,
) -> MultiStormDetentionResult:
    """Jointly size one basin + orifice satisfying outflow and depth caps across all design storms."""
    dt_s = dt_min * 60.0
    storm_arrays = {k: np.asarray(v, dtype=float) for k, v in storms_dict.items()}

    def gov_storage(a_b: float, a_o: float) -> float:
        return max(float(np.max(_route_hydrograph(q, dt_s, a_b, a_o, cd=cd)[0])) for q in storm_arrays.values())

    def objective(x: np.ndarray) -> float:
        a_b, a_o = float(x[0]), float(x[1])
        return land_cost_per_m2_dollar * a_b + excavation_cost_per_m3_dollar * gov_storage(a_b, a_o)

    constraints = []
    for q_arr in storm_arrays.values():
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda x, qa=q_arr: max_outflow_cap_m3s
                - float(np.max(_route_hydrograph(qa, dt_s, float(x[0]), float(x[1]), cd=cd)[1])),
            }
        )
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda x, qa=q_arr: max_depth_m
                - float(np.max(_route_hydrograph(qa, dt_s, float(x[0]), float(x[1]), cd=cd)[2])),
            }
        )

    best_res = None
    for init_area in (2500.0, 4500.0, 6500.0):
        r = minimize(
            objective,
            np.array([init_area, 0.32], dtype=float),
            method="SLSQP",
            bounds=[(200.0, 50_000.0), (0.02, 5.0)],
            constraints=constraints,
        )
        if r.success and (best_res is None or r.fun < best_res.fun):
            best_res = r
    if best_res is None:
        best_res = minimize(
            objective,
            np.array([4500.0, 0.32], dtype=float),
            method="SLSQP",
            bounds=[(200.0, 50_000.0), (0.02, 5.0)],
            constraints=constraints,
        )

    a_b, a_o = float(best_res.x[0]), float(best_res.x[1])
    points: list[MultiStormDetentionPoint] = []
    gov_s = 0.0
    gov_d = 0.0
    gov_q = 0.0
    for sname, qa in storm_arrays.items():
        st, outf, dep = _route_hydrograph(qa, dt_s, a_b, a_o, cd=cd)
        ms = float(np.max(st))
        md = float(np.max(dep))
        mq = float(np.max(outf))
        gov_s = max(gov_s, ms)
        gov_d = max(gov_d, md)
        gov_q = max(gov_q, mq)
        points.append(
            MultiStormDetentionPoint(
                storm_name=sname,
                peak_inflow_m3s=round(float(np.max(qa)), 3),
                peak_outflow_m3s=round(mq, 3),
                max_depth_m=round(md, 2),
                max_storage_m3=round(ms, 1),
                outflow_hydrograph_m3s=[round(float(v), 3) for v in outf],
                storage_m3=[round(float(v), 1) for v in st],
            )
        )

    est_cost = land_cost_per_m2_dollar * a_b + excavation_cost_per_m3_dollar * gov_s
    return MultiStormDetentionResult(
        status="optimal" if best_res.success else str(best_res.message),
        basin_area_m2=round(a_b, 1),
        orifice_area_m2=round(a_o, 4),
        governing_depth_m=round(gov_d, 2),
        governing_storage_m3=round(gov_s, 1),
        governing_peak_outflow_m3s=round(gov_q, 3),
        estimated_cost_dollar=round(est_cost, 2),
        storms=points,
    )


def sweep_outflow_cap_pareto(
    storms_dict: dict[str, list[float]],
    outflow_caps_m3s: tuple[float, ...] = (1.2, 1.5, 1.8, 2.2, 2.8),
    dt_min: float = 5.0,
    max_depth_m: float = 2.5,
) -> list[DetentionCapParetoPoint]:
    """Trace downstream flood-protection cap vs. basin CapEx Pareto frontier."""
    out: list[DetentionCapParetoPoint] = []
    for cap in outflow_caps_m3s:
        res = solve_multi_storm_detention(
            storms_dict, dt_min=dt_min, max_outflow_cap_m3s=float(cap), max_depth_m=max_depth_m
        )
        out.append(
            DetentionCapParetoPoint(
                max_outflow_cap_m3s=float(cap),
                status=res.status,
                basin_area_m2=res.basin_area_m2,
                orifice_area_m2=res.orifice_area_m2,
                governing_storage_m3=res.governing_storage_m3,
                estimated_cost_dollar=res.estimated_cost_dollar,
            )
        )
    return out
