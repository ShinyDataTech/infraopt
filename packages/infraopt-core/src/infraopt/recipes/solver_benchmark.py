"""Recipe 3.2: Cross-API solver ecosystem benchmark (highspy, Pyomo, SciPy, OR-Tools CP-SAT)."""

import time

import highspy
import numpy as np
import pyomo.environ as pyo
from ortools.sat.python import cp_model
from pydantic import BaseModel
from scipy.optimize import Bounds, LinearConstraint, milp

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class BenchmarkEntry(BaseModel):
    modeling_api: str
    solver_engine: str
    status: str
    objective_value: float
    selected_count: int
    build_time_ms: float
    solve_time_ms: float
    total_time_ms: float


class SolverBenchmarkResult(BaseModel):
    n_items: int
    budget: float
    entries: list[BenchmarkEntry]
    all_objectives_match: bool
    reference_objective: float


def benchmark_modeling_apis(
    n_items: int = 30,
    budget_ratio: float = 0.55,
    seed: int = 42,
    costs: list[float] | None = None,
    values: list[float] | None = None,
    budget: float | None = None,
) -> SolverBenchmarkResult:
    """Build and solve the exact same 0-1 knapsack problem across four Python APIs."""
    rng = np.random.default_rng(seed)
    if costs is None or values is None:
        c_arr = np.round(rng.uniform(120.0, 480.0, size=n_items), 0)
        # Mildly correlated benefit-to-cost creates a non-trivial integer knapsack
        v_arr = np.round(c_arr * rng.uniform(0.18, 0.28, size=n_items) + rng.uniform(5.0, 20.0, size=n_items), 0)
    else:
        c_arr = np.asarray(costs, dtype=float)
        v_arr = np.asarray(values, dtype=float)
        n_items = len(c_arr)

    cap = float(budget) if budget is not None else float(round(np.sum(c_arr) * budget_ratio, 0))
    entries: list[BenchmarkEntry] = []

    # 1. Direct highspy
    t0 = time.perf_counter()
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    for i in range(n_items):
        h.addVar(0.0, 1.0)
        h.changeColCost(i, -float(v_arr[i]))
        h.changeColIntegrality(i, highspy.HighsVarType.kInteger)
    h.addRow(-highspy.kHighsInf, cap, n_items, list(range(n_items)), c_arr.tolist())
    t1 = time.perf_counter()
    h.run()
    t2 = time.perf_counter()
    sol_h = h.getSolution()
    obj_h = float(sum(v_arr[i] for i in range(n_items) if sol_h.col_value[i] > 0.5))
    cnt_h = int(sum(1 for i in range(n_items) if sol_h.col_value[i] > 0.5))
    entries.append(
        BenchmarkEntry(
            modeling_api="highspy (Direct)",
            solver_engine="HiGHS",
            status=h.modelStatusToString(h.getModelStatus()).lower(),
            objective_value=round(obj_h, 2),
            selected_count=cnt_h,
            build_time_ms=round((t1 - t0) * 1000.0, 2),
            solve_time_ms=round((t2 - t1) * 1000.0, 2),
            total_time_ms=round((t2 - t0) * 1000.0, 2),
        )
    )

    # 2. Pyomo + appsi_highs
    t0 = time.perf_counter()
    m = pyo.ConcreteModel()
    m.I = pyo.RangeSet(0, n_items - 1)
    m.x = pyo.Var(m.I, domain=pyo.Binary)
    m.obj = pyo.Objective(expr=sum(float(v_arr[i]) * m.x[i] for i in m.I), sense=pyo.maximize)
    m.cap = pyo.Constraint(expr=sum(float(c_arr[i]) * m.x[i] for i in m.I) <= cap)
    t1 = time.perf_counter()
    meta = solve_pyomo_model(m, SolverConfig(backend="highs", time_limit_s=15.0, mip_rel_gap=0.0))
    t2 = time.perf_counter()
    obj_p = float(pyo.value(m.obj)) if meta.termination.lower() == "optimal" else 0.0
    cnt_p = int(sum(1 for i in m.I if float(pyo.value(m.x[i])) > 0.5)) if meta.termination.lower() == "optimal" else 0
    entries.append(
        BenchmarkEntry(
            modeling_api="Pyomo",
            solver_engine="appsi_highs",
            status=meta.termination.lower(),
            objective_value=round(obj_p, 2),
            selected_count=cnt_p,
            build_time_ms=round((t1 - t0) * 1000.0, 2),
            solve_time_ms=round((t2 - t1) * 1000.0, 2),
            total_time_ms=round((t2 - t0) * 1000.0, 2),
        )
    )

    # 3. SciPy milp (HiGHS)
    t0 = time.perf_counter()
    res_s = milp(
        c=-v_arr,
        integrality=np.ones(n_items),
        bounds=Bounds(np.zeros(n_items), np.ones(n_items)),
        constraints=LinearConstraint(c_arr.reshape(1, -1), -np.inf, cap),
    )
    t2 = time.perf_counter()
    obj_s = float(np.sum(v_arr[res_s.x > 0.5])) if res_s.success else 0.0
    cnt_s = int(np.sum(res_s.x > 0.5)) if res_s.success else 0
    entries.append(
        BenchmarkEntry(
            modeling_api="SciPy milp",
            solver_engine="HiGHS",
            status="optimal" if res_s.success else str(res_s.message),
            objective_value=round(obj_s, 2),
            selected_count=cnt_s,
            build_time_ms=0.0,
            solve_time_ms=round((t2 - t0) * 1000.0, 2),
            total_time_ms=round((t2 - t0) * 1000.0, 2),
        )
    )

    # 4. OR-Tools CP-SAT (integer-scaled by 100 if needed)
    scale = 100
    c_int = [int(round(float(x) * scale)) for x in c_arr]
    v_int = [int(round(float(x) * scale)) for x in v_arr]
    cap_int = int(round(cap * scale))
    t0 = time.perf_counter()
    cp = cp_model.CpModel()
    xs = [cp.NewBoolVar(f"x_{i}") for i in range(n_items)]
    cp.Add(sum(c_int[i] * xs[i] for i in range(n_items)) <= cap_int)
    cp.Maximize(sum(v_int[i] * xs[i] for i in range(n_items)))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 15.0
    t1 = time.perf_counter()
    st_cp = solver.Solve(cp)
    t2 = time.perf_counter()
    ok_cp = st_cp in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    obj_cp = float(sum(v_arr[i] for i in range(n_items) if solver.Value(xs[i]) == 1)) if ok_cp else 0.0
    cnt_cp = int(sum(1 for i in range(n_items) if solver.Value(xs[i]) == 1)) if ok_cp else 0
    entries.append(
        BenchmarkEntry(
            modeling_api="OR-Tools",
            solver_engine="CP-SAT",
            status="optimal" if st_cp == cp_model.OPTIMAL else solver.StatusName(st_cp).lower(),
            objective_value=round(obj_cp, 2),
            selected_count=cnt_cp,
            build_time_ms=round((t1 - t0) * 1000.0, 2),
            solve_time_ms=round((t2 - t1) * 1000.0, 2),
            total_time_ms=round((t2 - t0) * 1000.0, 2),
        )
    )

    objs = [e.objective_value for e in entries]
    ref = objs[0]
    all_match = all(abs(o - ref) <= 1e-2 for o in objs)

    return SolverBenchmarkResult(
        n_items=n_items,
        budget=round(cap, 2),
        entries=entries,
        all_objectives_match=all_match,
        reference_objective=ref,
    )
