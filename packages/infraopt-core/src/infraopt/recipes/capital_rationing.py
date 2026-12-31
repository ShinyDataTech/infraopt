"""Recipe 1.1: Multi-period 0-1 capital rationing MILP using highspy."""

import time

import highspy

from infraopt.schemas.portfolio import PortfolioProblem, SolveResult


def solve_capital_rationing(
    problem: PortfolioProblem,
    backend: str = "highs",
    time_limit_s: float = 30.0,
) -> SolveResult:
    """Maximize risk-reduction value across periods subject to budgets and crew limits."""
    t0 = time.perf_counter()
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(time_limit_s))

    candidates = problem.candidates
    n = len(candidates)
    budget_map = {b.period: b for b in problem.budgets}

    for c in candidates:
        lb = 1.0 if c.mandatory else 0.0
        ub = 1.0
        # HiGHS minimizes by default; negate value to maximize
        h.addVar(lb, ub)
        idx = h.getNumCol() - 1
        h.changeColCost(idx, -float(c.value))
        h.changeColIntegrality(idx, highspy.HighsVarType.kInteger)

    # Per-period budget and crew limits
    by_period: dict[int, list[int]] = {}
    by_asset: dict[str, list[int]] = {}
    for idx, c in enumerate(candidates):
        by_period.setdefault(c.period, []).append(idx)
        by_asset.setdefault(c.asset_id, []).append(idx)

    inf = highspy.kHighsInf
    for period, idxs in sorted(by_period.items()):
        pb = budget_map[period]
        h.addRow(
            -inf,
            float(pb.budget),
            len(idxs),
            idxs,
            [float(candidates[i].cost) for i in idxs],
        )
        if any(candidates[i].crew_days > 0.0 for i in idxs):
            h.addRow(
                -inf,
                float(pb.crew_limit),
                len(idxs),
                idxs,
                [float(candidates[i].crew_days) for i in idxs],
            )

    # At most one intervention per asset across all periods
    for _asset_id, idxs in by_asset.items():
        if len(idxs) > 1:
            h.addRow(-inf, 1.0, len(idxs), idxs, [1.0] * len(idxs))
        elif candidates[idxs[0]].mandatory and len(idxs) == 1:
            # Already enforced by lb=1.0
            pass

    h.run()
    status = h.modelStatusToString(h.getModelStatus())
    elapsed = time.perf_counter() - t0

    if status.lower() not in {"optimal"}:
        # Check if primal feasible solution exists under time limit
        info = h.getInfo()
        if info.primal_solution_status != highspy.SolutionStatus.kSolutionStatusFeasible:
            return SolveResult(
                status=status.lower(),
                objective_value=0.0,
                total_cost=0.0,
                selected_ids=[],
                solver_backend=backend,
                solve_time_s=round(elapsed, 4),
            )

    sol = h.getSolution()
    selected_ids: list[str] = []
    total_val = 0.0
    total_cost = 0.0
    for i in range(n):
        if sol.col_value[i] > 0.5:
            c = candidates[i]
            selected_ids.append(f"{c.asset_id}@T{c.period}")
            total_val += float(c.value)
            total_cost += float(c.cost)

    return SolveResult(
        status="optimal" if status.lower() == "optimal" else status.lower(),
        objective_value=round(total_val, 4),
        total_cost=round(total_cost, 2),
        selected_ids=selected_ids,
        solver_backend=backend,
        solve_time_s=round(elapsed, 4),
    )


def greedy_baseline_capital_rationing(problem: PortfolioProblem) -> SolveResult:
    """Rank candidates by value-to-cost ratio (greedy spreadsheet baseline) respecting budgets."""
    t0 = time.perf_counter()
    budget_rem = {b.period: float(b.budget) for b in problem.budgets}
    crew_rem = {b.period: float(b.crew_limit) for b in problem.budgets}
    chosen_assets: set[str] = set()
    selected_ids: list[str] = []
    total_val = 0.0
    total_cost = 0.0

    # First lock mandatory projects
    mandatory = [c for c in problem.candidates if c.mandatory]
    optional = [c for c in problem.candidates if not c.mandatory]

    for c in mandatory:
        if c.asset_id in chosen_assets:
            return SolveResult(
                status="infeasible",
                objective_value=0.0,
                total_cost=0.0,
                selected_ids=[],
                solver_backend="greedy_bcr",
                solve_time_s=round(time.perf_counter() - t0, 4),
            )
        if c.cost > budget_rem[c.period] + 1e-9 or c.crew_days > crew_rem[c.period] + 1e-9:
            return SolveResult(
                status="infeasible",
                objective_value=0.0,
                total_cost=0.0,
                selected_ids=[],
                solver_backend="greedy_bcr",
                solve_time_s=round(time.perf_counter() - t0, 4),
            )
        chosen_assets.add(c.asset_id)
        budget_rem[c.period] -= float(c.cost)
        crew_rem[c.period] -= float(c.crew_days)
        selected_ids.append(f"{c.asset_id}@T{c.period}")
        total_val += float(c.value)
        total_cost += float(c.cost)

    # Sort optional candidates by benefit-to-cost ratio descending
    optional_sorted = sorted(optional, key=lambda c: float(c.value) / float(c.cost), reverse=True)
    for c in optional_sorted:
        if c.asset_id in chosen_assets:
            continue
        if c.cost <= budget_rem[c.period] + 1e-9 and c.crew_days <= crew_rem[c.period] + 1e-9:
            chosen_assets.add(c.asset_id)
            budget_rem[c.period] -= float(c.cost)
            crew_rem[c.period] -= float(c.crew_days)
            selected_ids.append(f"{c.asset_id}@T{c.period}")
            total_val += float(c.value)
            total_cost += float(c.cost)

    return SolveResult(
        status="heuristic_greedy",
        objective_value=round(total_val, 4),
        total_cost=round(total_cost, 2),
        selected_ids=selected_ids,
        solver_backend="greedy_bcr",
        solve_time_s=round(time.perf_counter() - t0, 4),
    )


def budget_sweep_capital_rationing(
    problem: PortfolioProblem,
    multipliers: list[float] | None = None,
    backend: str = "highs",
    time_limit_s: float = 15.0,
) -> list[dict[str, float | int | str]]:
    """Sweep period budgets by multipliers and compare exact MILP against greedy BCR baseline."""
    mults = multipliers or [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
    rows: list[dict[str, float | int | str]] = []
    base_total_budget = sum(float(b.budget) for b in problem.budgets)

    for m in mults:
        scaled_budgets = [
            b.model_copy(update={"budget": float(b.budget) * float(m)}) for b in problem.budgets
        ]
        scaled_prob = problem.model_copy(update={"budgets": scaled_budgets})
        milp_res = solve_capital_rationing(scaled_prob, backend=backend, time_limit_s=time_limit_s)
        greedy_res = greedy_baseline_capital_rationing(scaled_prob)
        scaled_budget_sum = base_total_budget * float(m)
        gap = (
            round(milp_res.objective_value - greedy_res.objective_value, 4)
            if milp_res.status == "optimal" and greedy_res.status == "heuristic_greedy"
            else 0.0
        )
        rows.append(
            {
                "multiplier": round(float(m), 2),
                "total_budget": round(scaled_budget_sum, 2),
                "milp_status": milp_res.status,
                "milp_value": milp_res.objective_value,
                "milp_cost": milp_res.total_cost,
                "residual_cash": round(max(0.0, scaled_budget_sum - milp_res.total_cost), 2)
                if milp_res.status == "optimal"
                else 0.0,
                "milp_count": len(milp_res.selected_ids),
                "greedy_value": greedy_res.objective_value,
                "greedy_cost": greedy_res.total_cost,
                "milp_gain_over_greedy": gap,
            }
        )
    return rows
