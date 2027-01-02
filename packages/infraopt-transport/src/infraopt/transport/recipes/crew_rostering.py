"""Recipe 2.8: Vehicle blocking (min-cost matching) + fatigue-compliant crew set cover (CP-SAT)."""

import numpy as np
import pandas as pd
from ortools.sat.python import cp_model
from pydantic import BaseModel
from scipy.optimize import linear_sum_assignment


class CrewRosterResult(BaseModel):
    status: str
    total_cost_dollar: float
    duties_selected: int
    total_paid_hours: float
    selected_duty_ids: list[str]
    uncovered_pieces: list[str]


class VehicleBlock(BaseModel):
    block_id: str
    trip_ids: list[str]
    total_revenue_min: int
    total_deadhead_min: int
    start_min: int
    end_min: int


class IntegratedCrewBlockResult(BaseModel):
    vehicles_required: int
    total_trips: int
    total_revenue_min: int
    total_deadhead_min: int
    blocks: list[VehicleBlock]
    crew_result: CrewRosterResult
    pay_to_platform_ratio: float


def solve_crew_set_cover(
    piece_ids: list[str],
    duties_df: pd.DataFrame,
    max_paid_hours_per_duty: float | None = None,
    time_limit_s: float = 10.0,
) -> CrewRosterResult:
    """Select the minimum-cost set of fatigue-compliant duties covering all timetable pieces."""
    model = cp_model.CpModel()

    df = duties_df.copy()
    if max_paid_hours_per_duty is not None:
        df = df[df["paid_hours"].astype(float) <= float(max_paid_hours_per_duty)].reset_index(
            drop=True
        )

    duty_ids = df["duty_id"].astype(str).tolist()
    costs_cents = [int(round(float(c) * 100)) for c in df["cost_dollar"]]
    paid_hours = df["paid_hours"].astype(float).tolist()
    covers_map = df["covered_pieces"].tolist()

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
            total_cost_dollar=0.0,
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
            total_cost_dollar=0.0,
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
        total_cost_dollar=round(total_cost, 2),
        duties_selected=len(selected_ids),
        total_paid_hours=round(total_hours, 2),
        selected_duty_ids=selected_ids,
        uncovered_pieces=[],
    )


def solve_vehicle_blocking_and_crew(
    trips_df: pd.DataFrame,
    deadhead_map_min: dict[tuple[str, str], int],
    piece_ids: list[str],
    duties_df: pd.DataFrame,
    max_layover_min: int = 45,
    new_vehicle_penalty: float = 10_000.0,
    max_paid_hours_per_duty: float | None = None,
) -> IntegratedCrewBlockResult:
    """Stage 1: min-fleet, min-deadhead vehicle blocking via bipartite matching.
    Stage 2: fatigue-compliant crew set cover (OR-Tools CP-SAT).
    """
    trips = trips_df.sort_values("start_min").reset_index(drop=True)
    n = len(trips)
    ids = trips["trip_id"].astype(str).tolist()
    starts = trips["start_min"].astype(int).tolist()
    ends = trips["end_min"].astype(int).tolist()
    s_stops = trips["start_stop"].astype(str).tolist()
    e_stops = trips["end_stop"].astype(str).tolist()

    # Build (2n x 2n) assignment matrix: top-left real links; pull-in/pull-out arcs incur fleet penalty
    big_m = 1e7
    cost = np.full((n, n), big_m, dtype=float)
    # Use augmented matrix with n dummy "end-of-block" columns
    aug = np.full((n, 2 * n), big_m, dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dh = 0 if e_stops[i] == s_stops[j] else deadhead_map_min.get((e_stops[i], s_stops[j]), 15)
            layover = starts[j] - (ends[i] + dh)
            if 0 <= layover <= max_layover_min:
                aug[i, j] = dh + 0.1 * layover
                cost[i, j] = dh
        # Dummy column j = n + i means trip i ends its vehicle block (no successor)
        aug[i, n + i] = new_vehicle_penalty

    row_ind, col_ind = linear_sum_assignment(aug)
    successor: dict[int, int] = {}
    has_pred: set[int] = set()
    for r, c in zip(row_ind, col_ind, strict=True):
        if c < n and aug[r, c] < big_m / 2:
            successor[int(r)] = int(c)
            has_pred.add(int(c))

    blocks: list[VehicleBlock] = []
    tot_rev = 0
    tot_dh = 0
    blk_num = 1
    for i in range(n):
        if i in has_pred:
            continue
        chain = [i]
        dh_sum = 0
        cur = i
        while cur in successor:
            nxt = successor[cur]
            dh_sum += 0 if e_stops[cur] == s_stops[nxt] else deadhead_map_min.get(
                (e_stops[cur], s_stops[nxt]), 15
            )
            chain.append(nxt)
            cur = nxt
        rev_sum = sum(ends[k] - starts[k] for k in chain)
        tot_rev += rev_sum
        tot_dh += dh_sum
        blocks.append(
            VehicleBlock(
                block_id=f"BLK{blk_num}",
                trip_ids=[ids[k] for k in chain],
                total_revenue_min=rev_sum,
                total_deadhead_min=dh_sum,
                start_min=starts[chain[0]],
                end_min=ends[chain[-1]],
            )
        )
        blk_num += 1

    crew_res = solve_crew_set_cover(
        piece_ids=piece_ids,
        duties_df=duties_df,
        max_paid_hours_per_duty=max_paid_hours_per_duty,
    )
    platform_h = (tot_rev + tot_dh) / 60.0
    ratio = crew_res.total_paid_hours / platform_h if platform_h > 0 else 0.0

    return IntegratedCrewBlockResult(
        vehicles_required=len(blocks),
        total_trips=n,
        total_revenue_min=tot_rev,
        total_deadhead_min=tot_dh,
        blocks=blocks,
        crew_result=crew_res,
        pay_to_platform_ratio=round(ratio, 3),
    )
