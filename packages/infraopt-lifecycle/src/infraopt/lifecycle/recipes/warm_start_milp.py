"""Recipe 6.8: ML warm-start predictor and cold-vs-warm MILP benchmark."""

import time

import numpy as np
import pyomo.environ as pyo
from pydantic import BaseModel
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class WarmStartBenchmarkResult(BaseModel):
    cold_status: str
    warm_status: str
    cold_solve_time_s: float
    warm_solve_time_s: float
    speedup_factor: float
    cold_objective: float
    warm_objective: float
    hint_match_accuracy_pct: float


def fit_binary_warm_starter(
    X_features: np.ndarray,
    Y_optimal_binaries: np.ndarray,
) -> MultiOutputClassifier:
    """Train a lightweight multi-output classifier predicting optimal binary MILP decisions."""
    clf = MultiOutputClassifier(LogisticRegression(max_iter=500))
    clf.fit(X_features, Y_optimal_binaries)
    return clf


def benchmark_cold_vs_warm_knapsack(
    costs: np.ndarray,
    values: np.ndarray,
    budget: float,
    predicted_hint: np.ndarray | None = None,
    solver_cfg: SolverConfig | None = None,
) -> WarmStartBenchmarkResult:
    """Compare cold-start vs. ML warm-start solve time on a 0-1 capital selection MILP."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0, mip_rel_gap=0.0)
    n = len(costs)

    def build_model() -> pyo.ConcreteModel:
        m = pyo.ConcreteModel()
        m.I = pyo.RangeSet(0, n - 1)
        m.x = pyo.Var(m.I, domain=pyo.Binary)
        m.obj = pyo.Objective(
            expr=sum(float(values[i]) * m.x[i] for i in m.I), sense=pyo.maximize
        )
        m.cap = pyo.Constraint(expr=sum(float(costs[i]) * m.x[i] for i in m.I) <= float(budget))
        return m

    m_cold = build_model()
    t0 = time.perf_counter()
    meta_cold = solve_pyomo_model(m_cold, cfg)
    t_cold = time.perf_counter() - t0
    obj_cold = float(pyo.value(m_cold.obj)) if meta_cold.termination.lower() == "optimal" else 0.0
    x_cold = (
        np.array([int(round(float(pyo.value(m_cold.x[i])))) for i in range(n)])
        if meta_cold.termination.lower() == "optimal"
        else np.zeros(n, dtype=int)
    )

    m_warm = build_model()
    if predicted_hint is not None:
        for i in range(n):
            m_warm.x[i].set_value(int(predicted_hint[i]))

    t1 = time.perf_counter()
    meta_warm = solve_pyomo_model(m_warm, cfg)
    t_warm = time.perf_counter() - t1
    obj_warm = float(pyo.value(m_warm.obj)) if meta_warm.termination.lower() == "optimal" else 0.0

    speedup = (t_cold / t_warm) if t_warm > 1e-6 else 1.0
    acc_pct = (
        float(np.mean(np.asarray(predicted_hint) == x_cold) * 100.0)
        if predicted_hint is not None
        else 0.0
    )

    return WarmStartBenchmarkResult(
        cold_status=meta_cold.termination,
        warm_status=meta_warm.termination,
        cold_solve_time_s=round(t_cold, 4),
        warm_solve_time_s=round(t_warm, 4),
        speedup_factor=round(speedup, 2),
        cold_objective=round(obj_cold, 2),
        warm_objective=round(obj_warm, 2),
        hint_match_accuracy_pct=round(acc_pct, 1),
    )
