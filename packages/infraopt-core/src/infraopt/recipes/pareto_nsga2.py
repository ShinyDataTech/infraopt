"""Recipe 10.1: Multi-objective cost vs. embodied carbon Pareto optimization (pymoo NSGA-II)."""

import numpy as np
from pydantic import BaseModel
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import ElementwiseProblem
from pymoo.optimize import minimize as pymoo_minimize


class ParetoDesignResult(BaseModel):
    pareto_count: int
    costs_dollar_m2: list[float]
    carbon_kg_m2: list[float]
    thickness_m: list[float]
    scm_fraction: list[float]
    knee_index: int


class SlabTradeOffProblem(ElementwiseProblem):
    """2-objective slab thickness vs. SCM replacement problem with stiffness constraint."""

    def __init__(self, min_stiffness_index: float = 0.032):
        self.min_stiffness_index = min_stiffness_index
        super().__init__(
            n_var=2,
            n_obj=2,
            n_ieq_constr=1,
            xl=np.array([0.15, 0.0]),
            xu=np.array([0.50, 0.60]),
        )

    def _evaluate(self, x, out, *args, **kwargs):
        t_m, scm = float(x[0]), float(x[1])
        concrete_cost = 680.0 * t_m * (1.0 - 0.14 * scm) + 45.0 * (scm**2)
        carbon = 320.0 * t_m * (1.0 - 0.55 * scm) + 12.0 * (t_m**1.5)
        stiffness = (t_m**3) * (1.0 - 0.25 * scm)
        g1 = self.min_stiffness_index - stiffness
        out["F"] = [concrete_cost, carbon]
        out["G"] = [g1]


def solve_cost_carbon_pareto(
    pop_size: int = 80,
    n_gen: int = 60,
    seed: int = 42,
    min_stiffness_index: float = 0.032,
) -> ParetoDesignResult:
    """Compute non-dominated cost vs. embodied carbon Pareto frontier using NSGA-II."""
    problem = SlabTradeOffProblem(min_stiffness_index=min_stiffness_index)
    algorithm = NSGA2(pop_size=pop_size)

    res = pymoo_minimize(problem, algorithm, ("n_gen", n_gen), seed=seed, verbose=False)
    if res.F is None or len(res.F) == 0:
        return ParetoDesignResult(
            pareto_count=0,
            costs_dollar_m2=[],
            carbon_kg_m2=[],
            thickness_m=[],
            scm_fraction=[],
            knee_index=-1,
        )

    F = np.atleast_2d(res.F)
    X = np.atleast_2d(res.X)
    order = np.argsort(F[:, 0])
    F = F[order]
    X = X[order]

    f_min = F.min(axis=0)
    span = F.max(axis=0) - f_min
    f_span = np.where(span > 1e-9, span, 1.0)
    dists = np.linalg.norm((F - f_min) / f_span, axis=1)
    knee_idx = int(np.argmin(dists))

    return ParetoDesignResult(
        pareto_count=len(F),
        costs_dollar_m2=[round(float(v), 2) for v in F[:, 0]],
        carbon_kg_m2=[round(float(v), 2) for v in F[:, 1]],
        thickness_m=[round(float(v), 3) for v in X[:, 0]],
        scm_fraction=[round(float(v), 3) for v in X[:, 1]],
        knee_index=knee_idx,
    )


class EpsilonParetoResult(BaseModel):
    point_count: int
    costs_dollar_m2: list[float]
    carbon_kg_m2: list[float]
    thickness_m: list[float]
    scm_fraction: list[float]


def solve_epsilon_constraint_slab(
    n_points: int = 15,
    min_stiffness_index: float = 0.032,
) -> EpsilonParetoResult:
    """Solve the exact epsilon-constraint frontier via SciPy SLSQP to benchmark NSGA-II."""
    from scipy.optimize import minimize

    def cost_fn(x):
        t_m, scm = float(x[0]), float(x[1])
        return 680.0 * t_m * (1.0 - 0.14 * scm) + 45.0 * (scm**2)

    def carbon_fn(x):
        t_m, scm = float(x[0]), float(x[1])
        return 320.0 * t_m * (1.0 - 0.55 * scm) + 12.0 * (t_m**1.5)

    def stiff_con(x):
        t_m, scm = float(x[0]), float(x[1])
        return (t_m**3) * (1.0 - 0.25 * scm) - min_stiffness_index

    bounds = [(0.15, 0.50), (0.0, 0.60)]
    r_min_c = minimize(carbon_fn, [0.32, 0.55], bounds=bounds, constraints={"type": "ineq", "fun": stiff_con}, method="SLSQP")
    r_min_cost = minimize(cost_fn, [0.32, 0.05], bounds=bounds, constraints={"type": "ineq", "fun": stiff_con}, method="SLSQP")
    c_lo = float(carbon_fn(r_min_c.x))
    c_hi = float(carbon_fn(r_min_cost.x))

    costs, carbs, thicks, scms = [], [], [], []
    for eps in np.linspace(c_lo, c_hi, n_points):
        cons = [
            {"type": "ineq", "fun": stiff_con},
            {"type": "ineq", "fun": lambda x, e=eps: float(e) - carbon_fn(x)},
        ]
        res = minimize(cost_fn, [0.34, 0.30], bounds=bounds, constraints=cons, method="SLSQP")
        if res.success:
            costs.append(round(float(cost_fn(res.x)), 2))
            carbs.append(round(float(carbon_fn(res.x)), 2))
            thicks.append(round(float(res.x[0]), 3))
            scms.append(round(float(res.x[1]), 3))

    return EpsilonParetoResult(
        point_count=len(costs),
        costs_dollar_m2=costs,
        carbon_kg_m2=carbs,
        thickness_m=thicks,
        scm_fraction=scms,
    )


class CorridorTriObjectiveProblem(ElementwiseProblem):
    """3-objective coastal corridor retrofit: min Cost, min Carbon, min Vulnerability (-Resilience)."""

    def __init__(self):
        super().__init__(
            n_var=3,
            n_obj=3,
            n_ieq_constr=1,
            xl=np.array([0.8, 0.10, 0.0]),
            xu=np.array([3.2, 0.75, 0.55]),
        )

    def _evaluate(self, x, out, *args, **kwargs):
        berm, perm, scm = float(x[0]), float(x[1]), float(x[2])
        # Cost ($k/km)
        cost = 420.0 * (berm**1.25) + 310.0 * perm + 180.0 * (scm**2) - 45.0 * scm * berm
        # Embodied carbon (tCO2e/km)
        carbon = 260.0 * berm * (1.0 - 0.52 * scm) + 95.0 * (1.0 - perm)
        # Resilience score (0-100, maximized -> minimize negative)
        resilience = min(100.0, 22.0 * berm + 38.0 * perm + 6.0 * (1.0 - 0.15 * scm))
        # Minimum flood protection constraint
        g1 = 55.0 - resilience
        out["F"] = [cost, carbon, -resilience]
        out["G"] = [g1]


class TriObjectiveParetoResult(BaseModel):
    pareto_count: int
    costs_kdollar_km: list[float]
    carbon_t_km: list[float]
    resilience_score: list[float]
    berm_height_m: list[float]
    permeable_frac: list[float]
    scm_fraction: list[float]
    topsis_index: int
    topsis_scores: list[float]


def solve_tri_objective_corridor_pareto(
    pop_size: int = 80,
    n_gen: int = 50,
    weights: tuple[float, float, float] = (0.4, 0.3, 0.3),
    seed: int = 42,
) -> TriObjectiveParetoResult:
    """Compute 3-objective Cost vs. Carbon vs. Resilience Pareto front with TOPSIS ranking."""
    prob = CorridorTriObjectiveProblem()
    res = pymoo_minimize(prob, NSGA2(pop_size=pop_size), ("n_gen", n_gen), seed=seed, verbose=False)
    if res.F is None or len(res.F) == 0:
        return TriObjectiveParetoResult(
            pareto_count=0,
            costs_kdollar_km=[],
            carbon_t_km=[],
            resilience_score=[],
            berm_height_m=[],
            permeable_frac=[],
            scm_fraction=[],
            topsis_index=-1,
            topsis_scores=[],
        )

    F = np.atleast_2d(res.F)
    X = np.atleast_2d(res.X)
    order = np.argsort(F[:, 0])
    F = F[order]
    X = X[order]

    # TOPSIS ranking over normalized objectives (all minimized)
    w = np.asarray(weights, dtype=float)
    w = w / np.sum(w)
    denom = np.linalg.norm(F, axis=0)
    denom = np.where(denom > 1e-9, denom, 1.0)
    V = (F / denom) * w
    ideal_best = V.min(axis=0)
    ideal_worst = V.max(axis=0)
    d_pos = np.linalg.norm(V - ideal_best, axis=1)
    d_neg = np.linalg.norm(V - ideal_worst, axis=1)
    scores = d_neg / np.maximum(d_pos + d_neg, 1e-9)
    top_idx = int(np.argmax(scores))

    return TriObjectiveParetoResult(
        pareto_count=len(F),
        costs_kdollar_km=[round(float(v), 2) for v in F[:, 0]],
        carbon_t_km=[round(float(v), 2) for v in F[:, 1]],
        resilience_score=[round(float(-v), 2) for v in F[:, 2]],
        berm_height_m=[round(float(v), 3) for v in X[:, 0]],
        permeable_frac=[round(float(v), 3) for v in X[:, 1]],
        scm_fraction=[round(float(v), 3) for v in X[:, 2]],
        topsis_index=top_idx,
        topsis_scores=[round(float(s), 4) for s in scores],
    )
