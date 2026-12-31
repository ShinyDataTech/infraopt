"""Recipe 5.4: Low-carbon reinforced concrete beam sizing NLP (SciPy SLSQP)."""

import numpy as np
from pydantic import BaseModel
from scipy.optimize import minimize


class RCBeamResult(BaseModel):
    status: str
    width_mm: float
    effective_depth_mm: float
    total_depth_mm: float
    rebar_area_mm2: float
    capacity_knm: float
    cost_nzd_per_m: float
    carbon_kgco2e_per_m: float
    steel_ratio_pct: float


def solve_rc_beam_sizing(
    factored_moment_knm: float = 280.0,
    width_mm: float = 300.0,
    cover_mm: float = 50.0,
    fc_mpa: float = 32.0,
    fy_mpa: float = 500.0,
    phi: float = 0.85,
    alpha1: float = 0.85,
    beta1: float = 0.82,
    carbon_weight: float = 0.0,
    concrete_cost_nzd_m3: float = 320.0,
    steel_cost_nzd_kg: float = 3.20,
    concrete_epd_kg_m3: float = 280.0,
    steel_epd_kg_kg: float = 1.40,
    d_min_mm: float = 250.0,
    d_max_mm: float = 900.0,
) -> RCBeamResult:
    """Optimize RC beam depth (d) and rebar area (As) for minimum cost or embodied carbon."""
    b = float(width_mm)
    rho_min = 0.0025

    def eval_metrics(d: float, a_s: float) -> tuple[float, float, float]:
        h = d + cover_mm
        conc_vol_m3 = (b * h) * 1e-6
        steel_mass_kg = (a_s * 1e-6) * 7850.0
        cost = concrete_cost_nzd_m3 * conc_vol_m3 + steel_cost_nzd_kg * steel_mass_kg
        carbon = concrete_epd_kg_m3 * conc_vol_m3 + steel_epd_kg_kg * steel_mass_kg
        a_block = (a_s * fy_mpa) / (alpha1 * fc_mpa * b)
        cap_knm = phi * a_s * fy_mpa * (d - 0.5 * a_block) * 1e-6
        return cost, carbon, cap_knm

    def objective(x: np.ndarray) -> float:
        cost, carbon, _ = eval_metrics(float(x[0]), float(x[1]))
        return (1.0 - carbon_weight) * cost + carbon_weight * carbon

    constraints = [
        {"type": "ineq", "fun": lambda x: eval_metrics(float(x[0]), float(x[1]))[2] - factored_moment_knm},
        {
            "type": "ineq",
            "fun": lambda x: 0.45 * float(x[0])
            - ((float(x[1]) * fy_mpa) / (alpha1 * fc_mpa * b)) / beta1,
        },
        {"type": "ineq", "fun": lambda x: float(x[1]) - rho_min * b * float(x[0])},
    ]

    x0 = np.array([500.0, 1800.0], dtype=float)
    bounds = [(d_min_mm, d_max_mm), (300.0, 8000.0)]
    res = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints)
    d_opt, as_opt = float(res.x[0]), float(res.x[1])
    cost_v, carb_v, cap_v = eval_metrics(d_opt, as_opt)

    return RCBeamResult(
        status="optimal" if res.success else str(res.message),
        width_mm=round(b, 1),
        effective_depth_mm=round(d_opt, 1),
        total_depth_mm=round(d_opt + cover_mm, 1),
        rebar_area_mm2=round(as_opt, 1),
        capacity_knm=round(cap_v, 2),
        cost_nzd_per_m=round(cost_v, 2),
        carbon_kgco2e_per_m=round(carb_v, 2),
        steel_ratio_pct=round((as_opt / (b * d_opt)) * 100.0, 3),
    )
