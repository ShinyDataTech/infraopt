"""Recipe 5.2: Minimum-weight 2D truss sizing LP using SciPy HiGHS."""

import math

import numpy as np
import pandas as pd
from pydantic import BaseModel
from scipy.optimize import linprog


class TrussSizingResult(BaseModel):
    status: str
    total_mass_kg: float
    member_areas_mm2: dict[str, float]
    member_forces_kn: dict[str, float]
    member_utilization_pct: dict[str, float]


def solve_truss_sizing_lp(
    nodes_df: pd.DataFrame,
    members_df: pd.DataFrame,
    allowable_stress_mpa: float = 250.0,
    density_kg_m3: float = 7850.0,
    min_area_mm2: float = 50.0,
) -> TrussSizingResult:
    """Minimize steel mass (kg) of a 2D pin-jointed truss under equilibrium and stress limits."""
    nodes = nodes_df["node_id"].astype(str).tolist()
    node_idx = {nid: i for i, nid in enumerate(nodes)}
    n_eq = 2 * len(nodes)
    m_ids = members_df["member_id"].astype(str).tolist()
    n_mem = len(m_ids)

    reactions: list[tuple[int, int]] = []
    b_eq = np.zeros(n_eq, dtype=float)
    for r in nodes_df.itertuples(index=False):
        i = node_idx[str(r.node_id)]
        b_eq[2 * i] = -float(r.fx_kn)
        b_eq[2 * i + 1] = -float(r.fy_kn)
        if bool(r.fix_x):
            reactions.append((i, 0))
        if bool(r.fix_y):
            reactions.append((i, 1))
    n_react = len(reactions)

    n_vars = 2 * n_mem + n_react
    c = np.zeros(n_vars, dtype=float)
    A_eq = np.zeros((n_eq, n_vars), dtype=float)
    A_ub = np.zeros((2 * n_mem, n_vars), dtype=float)
    b_ub = np.zeros(2 * n_mem, dtype=float)

    node_coords = {
        str(r.node_id): (float(r.x_m), float(r.y_m)) for r in nodes_df.itertuples(index=False)
    }
    sigma_kn_mm2 = allowable_stress_mpa * 1e-3

    for e, mr in enumerate(members_df.itertuples(index=False)):
        u, v = str(mr.from_node), str(mr.to_node)
        i1, i2 = node_idx[u], node_idx[v]
        x1, y1 = node_coords[u]
        x2, y2 = node_coords[v]
        dx, dy = x2 - x1, y2 - y1
        length_m = math.hypot(dx, dy)
        cx, cy = dx / length_m, dy / length_m
        c[e] = density_kg_m3 * length_m * 1e-6

        f_col = n_mem + e
        A_eq[2 * i1, f_col] += cx
        A_eq[2 * i1 + 1, f_col] += cy
        A_eq[2 * i2, f_col] -= cx
        A_eq[2 * i2 + 1, f_col] -= cy

        A_ub[2 * e, f_col] = 1.0
        A_ub[2 * e, e] = -sigma_kn_mm2
        A_ub[2 * e + 1, f_col] = -1.0
        A_ub[2 * e + 1, e] = -sigma_kn_mm2

    for r_k, (i, axis) in enumerate(reactions):
        A_eq[2 * i + axis, 2 * n_mem + r_k] = 1.0

    bounds = [(min_area_mm2, None)] * n_mem + [(None, None)] * (n_mem + n_react)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        return TrussSizingResult(
            status=str(res.message),
            total_mass_kg=0.0,
            member_areas_mm2={},
            member_forces_kn={},
            member_utilization_pct={},
        )

    areas: dict[str, float] = {}
    forces: dict[str, float] = {}
    utils: dict[str, float] = {}
    for e, mid in enumerate(m_ids):
        a_val = float(res.x[e])
        f_val = float(res.x[n_mem + e])
        cap_kn = sigma_kn_mm2 * a_val
        areas[mid] = round(a_val, 1)
        forces[mid] = round(f_val, 2)
        utils[mid] = round((abs(f_val) / cap_kn) * 100.0 if cap_kn > 0 else 0.0, 1)

    return TrussSizingResult(
        status="optimal",
        total_mass_kg=round(float(res.fun), 2),
        member_areas_mm2=areas,
        member_forces_kn=forces,
        member_utilization_pct=utils,
    )
