"""Recipe 6.10: 3-objective Cost vs. Carbon vs. Equity/Resilience portfolio Pareto (pymoo)."""

import numpy as np
import pandas as pd
from pydantic import BaseModel
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from pymoo.optimize import minimize as pymoo_minimize


class PortfolioParetoPoint(BaseModel):
    total_cost_nzd: float
    total_carbon_tco2e: float
    total_equity_score: float
    selected_project_ids: list[str]


class TripleObjectiveParetoResult(BaseModel):
    status: str
    pareto_count: int
    knee_index: int
    knee_point: PortfolioParetoPoint
    frontier: list[PortfolioParetoPoint]


class InfrastructurePortfolioProblem(ElementwiseProblem):
    """3-objective binary portfolio: Cost vs. Carbon vs. -Equity/Resilience."""

    def __init__(
        self,
        costs: np.ndarray,
        carbons: np.ndarray,
        equities: np.ndarray,
        max_budget_nzd: float,
    ):
        self.costs = costs
        self.carbons = carbons
        self.equities = equities
        self.max_budget = max_budget_nzd
        super().__init__(n_var=len(costs), n_obj=3, n_ieq_constr=1, xl=0, xu=1, vtype=bool)

    def _evaluate(self, x, out, *args, **kwargs):
        sel = np.asarray(x, dtype=bool)
        tot_cost = float(np.sum(self.costs[sel]))
        tot_carbon = float(np.sum(self.carbons[sel]))
        tot_equity = float(np.sum(self.equities[sel]))
        out["F"] = [tot_cost, tot_carbon, -tot_equity]
        out["G"] = [tot_cost - self.max_budget]


def solve_cost_carbon_equity_pareto(
    projects_df: pd.DataFrame,
    max_budget_nzd: float,
    pop_size: int = 80,
    n_gen: int = 60,
    seed: int = 42,
) -> TripleObjectiveParetoResult:
    """Trace the 3D Pareto frontier balancing CapEx, lifecycle carbon, and community equity."""
    p_ids = projects_df["project_id"].astype(str).tolist()
    costs = projects_df["cost_nzd"].to_numpy(dtype=float)
    carbons = projects_df["lifecycle_carbon_tco2e"].to_numpy(dtype=float)
    equities = projects_df["equity_resilience_score"].to_numpy(dtype=float)

    problem = InfrastructurePortfolioProblem(
        costs=costs, carbons=carbons, equities=equities, max_budget_nzd=max_budget_nzd
    )
    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=BinaryRandomSampling(),
        crossover=TwoPointCrossover(),
        mutation=BitflipMutation(),
        eliminate_duplicates=True,
    )
    res = pymoo_minimize(problem, algorithm, ("n_gen", n_gen), seed=seed, verbose=False)

    if res.F is None or len(res.F) == 0:
        empty = PortfolioParetoPoint(
            total_cost_nzd=0.0,
            total_carbon_tco2e=0.0,
            total_equity_score=0.0,
            selected_project_ids=[],
        )
        return TripleObjectiveParetoResult(
            status="no_feasible_solution",
            pareto_count=0,
            knee_index=-1,
            knee_point=empty,
            frontier=[],
        )

    F = np.atleast_2d(res.F)
    X = np.atleast_2d(res.X)
    f_min = F.min(axis=0)
    span = F.max(axis=0) - f_min
    f_span = np.where(span > 1e-9, span, 1.0)
    knee_idx = int(np.argmin(np.linalg.norm((F - f_min) / f_span, axis=1)))

    frontier: list[PortfolioParetoPoint] = []
    for i in range(len(F)):
        sel_ids = [p_ids[j] for j in range(len(p_ids)) if bool(X[i, j])]
        frontier.append(
            PortfolioParetoPoint(
                total_cost_nzd=round(float(F[i, 0]), 2),
                total_carbon_tco2e=round(float(F[i, 1]), 2),
                total_equity_score=round(float(-F[i, 2]), 2),
                selected_project_ids=sel_ids,
            )
        )

    return TripleObjectiveParetoResult(
        status="optimal_pareto",
        pareto_count=len(frontier),
        knee_index=knee_idx,
        knee_point=frontier[knee_idx],
        frontier=frontier,
    )
