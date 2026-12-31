"""Solver-agnostic adapter and health diagnostics for infraopt."""

import importlib
from typing import Any, Literal

import pyomo.environ as pyo
from pydantic import BaseModel, Field

SolverBackend = Literal["highs", "cbc", "scip", "gurobi", "cplex"]


class SolverConfig(BaseModel):
    backend: SolverBackend = "highs"
    time_limit_s: float = Field(default=60.0, gt=0.0)
    mip_rel_gap: float = Field(default=0.01, ge=0.0, le=1.0)
    threads: int | None = Field(default=None, ge=1)
    tee: bool = False
    fallback_to_highs: bool = True


class SolverMeta(BaseModel):
    backend_used: str
    termination: str
    solver_status: str
    fallback_triggered: bool = False


def is_optimal_or_feasible(termination: str) -> bool:
    """Return True if a normalized solver termination indicates a usable solution."""
    return termination.lower() in {"optimal", "feasible", "maxtimelimit", "locallyoptimal"}


def get_pyomo_solver(cfg: SolverConfig) -> tuple[Any, bool]:
    """Instantiate a configured Pyomo solver with optional HiGHS fallback."""
    backend_map = {
        "highs": "appsi_highs",
        "cbc": "cbc",
        "scip": "scip",
        "gurobi": "gurobi",
        "cplex": "cplex",
    }

    solver_name = backend_map[cfg.backend]
    opt = pyo.SolverFactory(solver_name)
    fallback_triggered = False

    if opt is None or not opt.available(exception_flag=False):
        if cfg.fallback_to_highs and cfg.backend != "highs":
            opt = pyo.SolverFactory("appsi_highs")
            if opt is None or not opt.available(exception_flag=False):
                raise RuntimeError(
                    f"Solver '{cfg.backend}' unavailable and fallback 'appsi_highs' is not installed."
                )
            fallback_triggered = True
            solver_name = "appsi_highs"
        else:
            raise RuntimeError(
                f"Solver '{cfg.backend}' ({solver_name}) is not available in this environment."
            )

    if solver_name == "appsi_highs":
        opt.options["time_limit"] = cfg.time_limit_s
        opt.options["mip_rel_gap"] = cfg.mip_rel_gap
        if cfg.threads:
            opt.options["threads"] = cfg.threads
    elif solver_name == "gurobi":
        opt.options["TimeLimit"] = cfg.time_limit_s
        opt.options["MIPGap"] = cfg.mip_rel_gap
        if cfg.threads:
            opt.options["Threads"] = cfg.threads
    elif solver_name == "cbc":
        opt.options["seconds"] = cfg.time_limit_s
        opt.options["ratio"] = cfg.mip_rel_gap
    elif solver_name == "scip":
        opt.options["limits/time"] = cfg.time_limit_s
        opt.options["limits/gap"] = cfg.mip_rel_gap

    return opt, fallback_triggered


def solve_pyomo_model(model: pyo.ConcreteModel, cfg: SolverConfig) -> SolverMeta:
    """Solve a Pyomo model gracefully and return normalized solver metadata."""
    opt, used_fallback = get_pyomo_solver(cfg)
    try:
        results = opt.solve(model, tee=cfg.tee, load_solutions=False)
        term = str(results.solver.termination_condition)
        status = str(results.solver.status)
        if is_optimal_or_feasible(term) and len(results.solution) > 0:
            model.solutions.load_from(results)
    except Exception as exc:
        # appsi_highs may raise RuntimeError when a model is infeasible and load_solutions fails
        return SolverMeta(
            backend_used="highs" if used_fallback else cfg.backend,
            termination=str(exc),
            solver_status="error",
            fallback_triggered=used_fallback,
        )
    return SolverMeta(
        backend_used="highs" if used_fallback else cfg.backend,
        termination=term,
        solver_status=status,
        fallback_triggered=used_fallback,
    )


def check_solver_health() -> list[dict[str, Any]]:
    """Inspect installed open-source solvers and engines without leaking imports to UI code."""
    entries: list[dict[str, Any]] = []

    pyomo_highs_ok = False
    try:
        opt = pyo.SolverFactory("appsi_highs")
        pyomo_highs_ok = bool(opt is not None and opt.available(exception_flag=False))
    except Exception:
        pyomo_highs_ok = False
    entries.append(
        {
            "engine": "Pyomo + HiGHS (appsi_highs)",
            "role": "LP / MILP default backend",
            "available": pyomo_highs_ok,
            "version": getattr(pyo, "__version__", "unknown"),
        }
    )

    probes = [
        ("highspy", "Direct HiGHS MILP/LP API"),
        ("scipy", "HiGHS linprog / SLSQP / L-BFGS-B / least_squares"),
        ("ortools", "OR-Tools CP-SAT & RoutingModel"),
        ("cvxpy", "Convex QP / MPC modeling"),
        ("osqp", "OSQP convex QP solver"),
        ("pymoo", "NSGA-II multi-objective optimization"),
        ("sklearn", "GPR surrogates & warm-start ML"),
        ("pandera", "DataFrame contract validation"),
    ]
    for mod_name, role in probes:
        try:
            mod = importlib.import_module(mod_name)
            entries.append(
                {
                    "engine": mod_name,
                    "role": role,
                    "available": True,
                    "version": str(getattr(mod, "__version__", "installed")),
                }
            )
        except Exception:
            entries.append(
                {
                    "engine": mod_name,
                    "role": role,
                    "available": False,
                    "version": "not installed",
                }
            )
    return entries
