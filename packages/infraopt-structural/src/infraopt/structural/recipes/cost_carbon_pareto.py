"""Recipe 5.5: Structural floor grid cost vs. embodied carbon Pareto (pymoo NSGA-II)."""

import numpy as np
from pydantic import BaseModel
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import ElementwiseProblem
from pymoo.optimize import minimize as pymoo_minimize


class StructuralParetoResult(BaseModel):
    status: str
    pareto_count: int
    costs_nzd_m2: list[float]
    carbon_kgco2e_m2: list[float]
    spans_m: list[float]
    depths_mm: list[float]
    scm_fractions: list[float]
    knee_index: int
    knee_cost_nzd_m2: float
    knee_carbon_kgco2e_m2: float


class FloorGridProblem(ElementwiseProblem):
    """2-objective structural bay trade-off: Cost (NZD/m2) vs. Embodied Carbon (kgCO2e/m2)."""

    def __init__(self, max_span_to_depth: float = 24.0):
        self.max_span_to_depth = max_span_to_depth
        super().__init__(
            n_var=3,
            n_obj=2,
            n_ieq_constr=1,
            xl=np.array([6.0, 220.0, 0.0]),
            xu=np.array([12.0, 650.0, 0.65]),
        )

    def _evaluate(self, x, out, *args, **kwargs):
        span_m, depth_mm, scm_frac = float(x[0]), float(x[1]), float(x[2])
        conc_m3_per_m2 = (depth_mm / 1000.0) * (0.85 + 0.04 * span_m)
        steel_kg_per_m2 = 18.0 + 4.2 * span_m - 0.03 * depth_mm + 8.0 * scm_frac
        cost_m2 = (
            330.0 * conc_m3_per_m2 * (1.0 + 0.08 * scm_frac)
            + 3.35 * steel_kg_per_m2
            + 45.0 * (span_m / 6.0)
        )
        carbon_m2 = 295.0 * conc_m3_per_m2 * (1.0 - 0.62 * scm_frac) + 1.45 * steel_kg_per_m2
        g1 = (span_m * 1000.0) / depth_mm - self.max_span_to_depth
        out["F"] = [cost_m2, carbon_m2]
        out["G"] = [g1]


def solve_structural_cost_carbon_pareto(
    pop_size: int = 80,
    n_gen: int = 60,
    seed: int = 42,
    max_span_to_depth: float = 24.0,
) -> StructuralParetoResult:
    """Compute Cost vs. Embodied Carbon Pareto frontier for a structural floor grid."""
    problem = FloorGridProblem(max_span_to_depth=max_span_to_depth)
    algorithm = NSGA2(pop_size=pop_size)
    res = pymoo_minimize(problem, algorithm, ("n_gen", n_gen), seed=seed, verbose=False)

    if res.F is None or len(res.F) == 0:
        return StructuralParetoResult(
            status="no_feasible_solution",
            pareto_count=0,
            costs_nzd_m2=[],
            carbon_kgco2e_m2=[],
            spans_m=[],
            depths_mm=[],
            scm_fractions=[],
            knee_index=-1,
            knee_cost_nzd_m2=0.0,
            knee_carbon_kgco2e_m2=0.0,
        )

    F = np.atleast_2d(res.F)
    X = np.atleast_2d(res.X)
    order = np.argsort(F[:, 0])
    F = F[order]
    X = X[order]

    f_min = F.min(axis=0)
    span = F.max(axis=0) - f_min
    f_span = np.where(span > 1e-9, span, 1.0)
    knee_idx = int(np.argmin(np.linalg.norm((F - f_min) / f_span, axis=1)))

    return StructuralParetoResult(
        status="optimal_pareto",
        pareto_count=len(F),
        costs_nzd_m2=[round(float(v), 2) for v in F[:, 0]],
        carbon_kgco2e_m2=[round(float(v), 2) for v in F[:, 1]],
        spans_m=[round(float(v), 2) for v in X[:, 0]],
        depths_mm=[round(float(v), 1) for v in X[:, 1]],
        scm_fractions=[round(float(v), 3) for v in X[:, 2]],
        knee_index=knee_idx,
        knee_cost_nzd_m2=round(float(F[knee_idx, 0]), 2),
        knee_carbon_kgco2e_m2=round(float(F[knee_idx, 1]), 2),
    )
