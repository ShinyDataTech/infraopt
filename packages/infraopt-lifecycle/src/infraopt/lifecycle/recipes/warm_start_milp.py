"""Recipe 6.8 & 6.8b: ML warm-start predictor, feasibility repair & cold-vs-warm MILP pipeline."""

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


class WarmStartInstanceLog(BaseModel):
    instance_id: int
    budget_ratio: float
    raw_hint_feasible: bool
    hint_match_accuracy_pct: float
    cold_solve_time_s: float
    warm_solve_time_s: float
    cold_objective: float
    warm_objective: float


class WarmStartPipelineReport(BaseModel):
    n_items: int
    n_train: int
    n_test: int
    avg_hint_accuracy_pct: float
    raw_feasible_rate_pct: float
    avg_cold_time_s: float
    avg_warm_time_s: float
    avg_speedup_factor: float
    optimal_match_rate_pct: float
    instances: list[WarmStartInstanceLog]


def fit_binary_warm_starter(
    X_features: np.ndarray,
    Y_optimal_binaries: np.ndarray,
) -> MultiOutputClassifier:
    """Train a lightweight multi-output classifier predicting optimal binary MILP decisions."""
    clf = MultiOutputClassifier(LogisticRegression(max_iter=500))
    clf.fit(X_features, Y_optimal_binaries)
    return clf


def _solve_knapsack_exact(
    costs: np.ndarray,
    values: np.ndarray,
    budget: float,
    hint: np.ndarray | None = None,
    solver_cfg: SolverConfig | None = None,
) -> tuple[str, float, float, np.ndarray]:
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0, mip_rel_gap=0.0)
    n = len(costs)
    m = pyo.ConcreteModel()
    m.I = pyo.RangeSet(0, n - 1)
    m.x = pyo.Var(m.I, domain=pyo.Binary)
    m.obj = pyo.Objective(expr=sum(float(values[i]) * m.x[i] for i in m.I), sense=pyo.maximize)
    m.cap = pyo.Constraint(expr=sum(float(costs[i]) * m.x[i] for i in m.I) <= float(budget))
    if hint is not None:
        for i in range(n):
            m.x[i].set_value(int(hint[i]))
    t0 = time.perf_counter()
    meta = solve_pyomo_model(m, cfg)
    dt = time.perf_counter() - t0
    if meta.termination.lower() == "optimal":
        obj = float(pyo.value(m.obj))
        sol = np.array([int(round(float(pyo.value(m.x[i])))) for i in range(n)], dtype=int)
    else:
        obj = 0.0
        sol = np.zeros(n, dtype=int)
    return meta.termination, dt, obj, sol


def benchmark_cold_vs_warm_knapsack(
    costs: np.ndarray,
    values: np.ndarray,
    budget: float,
    predicted_hint: np.ndarray | None = None,
    solver_cfg: SolverConfig | None = None,
) -> WarmStartBenchmarkResult:
    """Compare cold-start vs. ML warm-start solve time on a 0-1 capital selection MILP."""
    cold_st, t_cold, obj_cold, x_cold = _solve_knapsack_exact(costs, values, budget, None, solver_cfg)
    warm_st, t_warm, obj_warm, _ = _solve_knapsack_exact(costs, values, budget, predicted_hint, solver_cfg)
    speedup = (t_cold / t_warm) if t_warm > 1e-6 else 1.0
    acc_pct = (
        float(np.mean(np.asarray(predicted_hint) == x_cold) * 100.0)
        if predicted_hint is not None
        else 0.0
    )
    return WarmStartBenchmarkResult(
        cold_status=cold_st,
        warm_status=warm_st,
        cold_solve_time_s=round(t_cold, 4),
        warm_solve_time_s=round(t_warm, 4),
        speedup_factor=round(speedup, 2),
        cold_objective=round(obj_cold, 2),
        warm_objective=round(obj_warm, 2),
        hint_match_accuracy_pct=round(acc_pct, 1),
    )


def _repair_hint_greedy(hint: np.ndarray, costs: np.ndarray, values: np.ndarray, budget: float) -> np.ndarray:
    """Drop lowest value-to-cost selected items until the hint satisfies the budget constraint."""
    repaired = hint.copy().astype(int)
    while float(np.dot(repaired, costs)) > budget + 1e-9:
        sel = np.where(repaired == 1)[0]
        if len(sel) == 0:
            break
        ratios = values[sel] / np.maximum(costs[sel], 1e-6)
        drop_idx = sel[int(np.argmin(ratios))]
        repaired[drop_idx] = 0
    return repaired


def evaluate_ml_warmstart_pipeline(
    base_costs: np.ndarray,
    base_values: np.ndarray,
    n_train: int = 24,
    n_test: int = 8,
    seed: int = 608,
) -> WarmStartPipelineReport:
    """Recipe 6.8b: Train logistic warm-starter on solved MILP history and benchmark on unseen budgets."""
    rng = np.random.default_rng(seed)
    n = len(base_costs)
    tot_cost = float(np.sum(base_costs))
    cfg = SolverConfig(backend="highs", time_limit_s=15.0, mip_rel_gap=0.0)

    X_tr, Y_tr = [], []
    for _ in range(n_train):
        b_ratio = float(rng.uniform(0.30, 0.72))
        v_mult = rng.uniform(0.92, 1.08, size=n)
        vals = base_values * v_mult
        bud = b_ratio * tot_cost
        _, _, _, sol = _solve_knapsack_exact(base_costs, vals, bud, None, cfg)
        X_tr.append(np.concatenate([[b_ratio], v_mult]))
        Y_tr.append(sol)

    X_tr_arr = np.asarray(X_tr, dtype=float)
    Y_tr_arr = np.asarray(Y_tr, dtype=int)

    # Handle constant-class columns safely so MultiOutputClassifier always fits cleanly
    const_mask = np.array([len(np.unique(Y_tr_arr[:, j])) > 1 for j in range(n)])
    clf = None
    if const_mask.any():
        clf = fit_binary_warm_starter(X_tr_arr, Y_tr_arr[:, const_mask])

    logs: list[WarmStartInstanceLog] = []
    exact_matches = 0
    raw_feasible = 0
    for idx in range(n_test):
        b_ratio = float(rng.uniform(0.32, 0.70))
        v_mult = rng.uniform(0.92, 1.08, size=n)
        vals = base_values * v_mult
        bud = b_ratio * tot_cost
        feat = np.concatenate([[b_ratio], v_mult]).reshape(1, -1)

        hint = np.array([int(Y_tr_arr[0, j]) for j in range(n)], dtype=int)
        if clf is not None:
            pred_var = clf.predict(feat)[0]
            hint[const_mask] = pred_var

        is_feas = bool(float(np.dot(hint, base_costs)) <= bud + 1e-9)
        if is_feas:
            raw_feasible += 1
        repaired_hint = _repair_hint_greedy(hint, base_costs, vals, bud)

        _, t_cold, obj_cold, sol_cold = _solve_knapsack_exact(base_costs, vals, bud, None, cfg)
        _, t_warm, obj_warm, _ = _solve_knapsack_exact(base_costs, vals, bud, repaired_hint, cfg)
        if abs(obj_cold - obj_warm) <= 1e-6:
            exact_matches += 1
        acc = float(np.mean(repaired_hint == sol_cold) * 100.0)
        logs.append(
            WarmStartInstanceLog(
                instance_id=idx + 1,
                budget_ratio=round(b_ratio, 3),
                raw_hint_feasible=is_feas,
                hint_match_accuracy_pct=round(acc, 1),
                cold_solve_time_s=round(t_cold, 4),
                warm_solve_time_s=round(t_warm, 4),
                cold_objective=round(obj_cold, 2),
                warm_objective=round(obj_warm, 2),
            )
        )

    avg_cold = sum(lg.cold_solve_time_s for lg in logs) / len(logs)
    avg_warm = sum(lg.warm_solve_time_s for lg in logs) / len(logs)
    return WarmStartPipelineReport(
        n_items=n,
        n_train=n_train,
        n_test=n_test,
        avg_hint_accuracy_pct=round(sum(lg.hint_match_accuracy_pct for lg in logs) / len(logs), 1),
        raw_feasible_rate_pct=round(raw_feasible / len(logs) * 100.0, 1),
        avg_cold_time_s=round(avg_cold, 4),
        avg_warm_time_s=round(avg_warm, 4),
        avg_speedup_factor=round(avg_cold / max(avg_warm, 1e-6), 2),
        optimal_match_rate_pct=round(exact_matches / len(logs) * 100.0, 1),
        instances=logs,
    )
