"""Recipe 2.8: Minimum-cost fatigue-compliant crew set-covering via OR-Tools CP-SAT."""

import pandas as pd
from ortools.sat.python import cp_model
from pydantic import BaseModel


class CrewRosterResult(BaseModel):
    status: str
    total_cost_nzd: float
    duties_selected: int
    total_paid_hours: float
    selected_duty_ids: list[str]
    uncovered_pieces: list[str]


def solve_crew_set_cover(
    piece_ids: list[str],
    duties_df: pd.DataFrame,
    time_limit_s: float = 10.0,
) -> CrewRosterResult:
    """Select the minimum-cost set of fatigue-compliant duties covering all timetable pieces."""
    model = cp_model.CpModel()

    duty_ids = duties_df["duty_id"].astype(str).tolist()
    costs_cents = [int(round(float(c) * 100)) for c in duties_df["cost_nzd"]]
    paid_hours = duties_df["paid_hours"].astype(float).tolist()
    covers_map = duties_df["covered_pieces"].tolist()

    y = [model.NewBoolVar(f"duty_{d}") for d in duty_ids]
    piece_to_duties: dict[str, list[int]] = {str(p): [] for p in piece_ids}
    for idx, covered in enumerate(covers_map):
        if isinstance(covered, str):
            items = [x.strip() for x in covered.split("|") if x.strip()]
        else:
            items = [str(x) for x in covered]
        for p in items:
            if p in piece_to_duties:
                piece_to_duties[p].append(idx)

    uncovered = [p for p, d_list in piece_to_duties.items() if len(d_list) == 0]
    if uncovered:
        return CrewRosterResult(
            status="infeasible_uncovered_pieces",
            total_cost_nzd=0.0,
            duties_selected=0,
            total_paid_hours=0.0,
            selected_duty_ids=[],
            uncovered_pieces=uncovered,
        )

    for d_list in piece_to_duties.values():
        model.Add(sum(y[i] for i in d_list) >= 1)

    model.Minimize(sum(costs_cents[i] * y[i] for i in range(len(duty_ids))))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    status_code = solver.Solve(model)
    status_name = solver.StatusName(status_code)

    if status_code not in {cp_model.OPTIMAL, cp_model.FEASIBLE}:
        return CrewRosterResult(
            status=status_name,
            total_cost_nzd=0.0,
            duties_selected=0,
            total_paid_hours=0.0,
            selected_duty_ids=[],
            uncovered_pieces=[],
        )

    selected_ids = [duty_ids[i] for i in range(len(duty_ids)) if solver.Value(y[i]) == 1]
    total_cost = (
        sum(costs_cents[i] for i in range(len(duty_ids)) if solver.Value(y[i]) == 1) / 100.0
    )
    total_hours = sum(paid_hours[i] for i in range(len(duty_ids)) if solver.Value(y[i]) == 1)

    return CrewRosterResult(
        status=status_name,
        total_cost_nzd=round(total_cost, 2),
        duties_selected=len(selected_ids),
        total_paid_hours=round(total_hours, 2),
        selected_duty_ids=selected_ids,
        uncovered_pieces=[],
    )
