"""Recipe 6.7 & 6.7b: GPR active-learning surrogate optimization loop & baseline benchmarks."""

from collections.abc import Callable

import numpy as np
from pydantic import BaseModel
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel


class SurrogateIterationLog(BaseModel):
    iteration: int
    predicted_mean: float
    predicted_std: float
    true_value: float
    abs_error: float


class ActiveSurrogateResult(BaseModel):
    status: str
    best_x: list[float]
    best_true_objective: float
    total_true_evaluations: int
    final_abs_error: float
    iteration_logs: list[SurrogateIterationLog]


class KappaSweepPoint(BaseModel):
    kappa: float
    best_true_objective: float
    final_abs_error: float
    mean_abs_error: float


class SurrogateBenchmarkReport(BaseModel):
    active_result: ActiveSurrogateResult
    random_best_by_eval: list[float]
    active_best_by_eval: list[float]
    random_final_best: float
    kappa_sweep: list[KappaSweepPoint]


def run_active_surrogate_optimization(
    true_simulator_fn: Callable[[np.ndarray], float],
    bounds: list[tuple[float, float]],
    n_init: int = 8,
    n_active_iters: int = 12,
    kappa: float = 1.96,
    seed: int = 42,
) -> ActiveSurrogateResult:
    """Minimize an expensive black-box engineering simulator using GPR active learning."""
    rng = np.random.default_rng(seed)
    lb = np.array([b[0] for b in bounds], dtype=float)
    ub = np.array([b[1] for b in bounds], dtype=float)
    dim = len(bounds)

    X_train = rng.uniform(lb, ub, size=(n_init, dim))
    y_train = np.array([float(true_simulator_fn(x)) for x in X_train], dtype=float)

    kernel = 1.0 * Matern(length_scale=0.5, length_scale_bounds=(0.05, 5.0), nu=2.5) + WhiteKernel(
        noise_level=1e-4, noise_level_bounds=(1e-6, 1e-1)
    )
    logs: list[SurrogateIterationLog] = []

    for it in range(1, n_active_iters + 1):
        gpr = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=2,
            random_state=seed,
        )
        gpr.fit(X_train, y_train)

        def acquisition(x_vec: np.ndarray, model=gpr) -> float:
            mu, std = model.predict(x_vec.reshape(1, -1), return_std=True)
            return float(mu[0] - kappa * std[0])

        best_acq = float("inf")
        x_next = X_train[0]
        for x0 in rng.uniform(lb, ub, size=(5, dim)):
            res = minimize(acquisition, x0, method="L-BFGS-B", bounds=bounds)
            if res.fun < best_acq:
                best_acq = float(res.fun)
                x_next = np.clip(res.x, lb, ub)

        mu_next, std_next = gpr.predict(x_next.reshape(1, -1), return_std=True)
        pred_mu = float(mu_next[0])
        pred_std = float(std_next[0])
        y_true = float(true_simulator_fn(x_next))
        err = abs(pred_mu - y_true)

        X_train = np.vstack([X_train, x_next.reshape(1, -1)])
        y_train = np.append(y_train, y_true)
        logs.append(
            SurrogateIterationLog(
                iteration=it,
                predicted_mean=round(pred_mu, 4),
                predicted_std=round(pred_std, 4),
                true_value=round(y_true, 4),
                abs_error=round(err, 4),
            )
        )

    best_idx = int(np.argmin(y_train))
    return ActiveSurrogateResult(
        status="converged",
        best_x=[round(float(v), 4) for v in X_train[best_idx]],
        best_true_objective=round(float(y_train[best_idx]), 4),
        total_true_evaluations=len(y_train),
        final_abs_error=logs[-1].abs_error if logs else 0.0,
        iteration_logs=logs,
    )


def default_engineering_simulator(x: np.ndarray) -> float:
    """Smooth nonlinear proxy mimicking a structural/hydraulic FEA-EPANET cost surface."""
    x1, x2 = float(x[0]), float(x[1])
    return float(
        1.8 * (x1 - 0.34) ** 2
        + 1.5 * (x2 - 0.71) ** 2
        + 0.25 * np.sin(5.0 * x1) * np.cos(4.0 * x2)
        + 0.45 * (x1 * x2 - 0.24) ** 2
        + 0.20
    )


def benchmark_surrogate_vs_random_and_kappa(
    bounds: list[tuple[float, float]] | None = None,
    n_init: int = 6,
    n_active_iters: int = 12,
    kappas: tuple[float, ...] = (0.5, 1.0, 1.96, 3.0),
    seed: int = 42,
) -> SurrogateBenchmarkReport:
    """Recipe 6.7b: Compare GPR active learning vs. random search and sweep LCB weight kappa."""
    bnds = bounds or [(0.0, 1.0), (0.0, 1.0)]
    active = run_active_surrogate_optimization(
        default_engineering_simulator, bnds, n_init=n_init, n_active_iters=n_active_iters, kappa=1.96, seed=seed
    )

    total_evals = n_init + n_active_iters
    rng = np.random.default_rng(seed)
    lb = np.array([b[0] for b in bnds], dtype=float)
    ub = np.array([b[1] for b in bnds], dtype=float)
    X_rand = rng.uniform(lb, ub, size=(total_evals, len(bnds)))
    y_rand = [default_engineering_simulator(x) for x in X_rand]
    rand_best = np.minimum.accumulate(y_rand)

    # Reconstruct active best-so-far starting from the same initial draws
    y_init = y_rand[:n_init]
    y_active_seq = list(y_init) + [lg.true_value for lg in active.iteration_logs]
    act_best = np.minimum.accumulate(y_active_seq)

    k_sweep: list[KappaSweepPoint] = []
    for k in kappas:
        r = run_active_surrogate_optimization(
            default_engineering_simulator, bnds, n_init=n_init, n_active_iters=n_active_iters, kappa=k, seed=seed
        )
        mean_err = sum(lg.abs_error for lg in r.iteration_logs) / max(1, len(r.iteration_logs))
        k_sweep.append(
            KappaSweepPoint(
                kappa=k,
                best_true_objective=r.best_true_objective,
                final_abs_error=r.final_abs_error,
                mean_abs_error=round(mean_err, 4),
            )
        )

    return SurrogateBenchmarkReport(
        active_result=active,
        random_best_by_eval=[round(float(v), 4) for v in rand_best],
        active_best_by_eval=[round(float(v), 4) for v in act_best],
        random_final_best=round(float(rand_best[-1]), 4),
        kappa_sweep=k_sweep,
    )
