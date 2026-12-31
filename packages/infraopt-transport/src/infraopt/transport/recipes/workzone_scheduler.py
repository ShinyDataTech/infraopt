"""Recipe 2.10: Multi-mode work-zone scheduling with conflict bans (OR-Tools CP-SAT)."""

import pandas as pd
from ortools.sat.python import cp_model
from pydantic import BaseModel


class ScheduledWorkZone(BaseModel):
    project_id: str
    mode: str
    start_slot: int
    end_slot: int
    direct_cost_nzd: float
    detour_cost_nzd: float


class WorkZoneScheduleResult(BaseModel):
    status: str
    total_social_cost_nzd: float
    total_direct_cost_nzd: float
    total_detour_cost_nzd: float
    makespan_slots: int
    schedule: list[ScheduledWorkZone]


def solve_workzone_schedule(
    modes_df: pd.DataFrame,
    conflict_pairs: list[tuple[str, str]],
    max_concurrent_crews: int = 2,
    horizon_slots: int = 30,
    detour_weight: float = 1.0,
    time_limit_s: float = 10.0,
) -> WorkZoneScheduleResult:
    """Schedule multi-mode roadwork projects minimizing direct + detour delay costs."""
    model = cp_model.CpModel()
    projects = sorted(modes_df["project_id"].astype(str).unique().tolist())

    mode_bools: dict[tuple[str, str], cp_model.IntVar] = {}
    mode_starts: dict[tuple[str, str], cp_model.IntVar] = {}
    mode_ends: dict[tuple[str, str], cp_model.IntVar] = {}
    proj_intervals: dict[str, list[cp_model.IntervalVar]] = {p: [] for p in projects}
    all_intervals: list[cp_model.IntervalVar] = []
    all_crews: list[int] = []
    obj_terms = []

    for row in modes_df.itertuples(index=False):
        pid = str(row.project_id)
        mname = str(row.mode)
        dur = int(row.duration_slots)
        crews = int(row.crews_required)
        direct_c = float(row.direct_cost_nzd)
        detour_c = float(row.detour_cost_nzd)

        b = model.NewBoolVar(f"x_{pid}_{mname}")
        start = model.NewIntVar(0, horizon_slots - dur, f"s_{pid}_{mname}")
        end = model.NewIntVar(dur, horizon_slots, f"e_{pid}_{mname}")
        interval = model.NewOptionalIntervalVar(start, dur, end, b, f"iv_{pid}_{mname}")

        mode_bools[(pid, mname)] = b
        mode_starts[(pid, mname)] = start
        mode_ends[(pid, mname)] = end
        proj_intervals[pid].append(interval)
        all_intervals.append(interval)
        all_crews.append(crews)
        obj_terms.append(int(round(direct_c + detour_weight * detour_c)) * b)

    for pid in projects:
        model.Add(sum(mode_bools[(p, m)] for (p, m) in mode_bools if p == pid) == 1)

    model.AddCumulative(all_intervals, all_crews, max_concurrent_crews)

    for p1, p2 in conflict_pairs:
        if p1 in proj_intervals and p2 in proj_intervals:
            model.AddNoOverlap(proj_intervals[p1] + proj_intervals[p2])

    model.Minimize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    status_code = solver.Solve(model)
    status_name = solver.StatusName(status_code)

    if status_code not in {cp_model.OPTIMAL, cp_model.FEASIBLE}:
        return WorkZoneScheduleResult(
            status=status_name,
            total_social_cost_nzd=0.0,
            total_direct_cost_nzd=0.0,
            total_detour_cost_nzd=0.0,
            makespan_slots=0,
            schedule=[],
        )

    schedule: list[ScheduledWorkZone] = []
    tot_direct = 0.0
    tot_detour = 0.0
    makespan = 0
    for row in modes_df.itertuples(index=False):
        pid = str(row.project_id)
        mname = str(row.mode)
        if solver.Value(mode_bools[(pid, mname)]) == 1:
            s = int(solver.Value(mode_starts[(pid, mname)]))
            e = int(solver.Value(mode_ends[(pid, mname)]))
            dc = float(row.direct_cost_nzd)
            tc = float(row.detour_cost_nzd)
            tot_direct += dc
            tot_detour += tc
            makespan = max(makespan, e)
            schedule.append(
                ScheduledWorkZone(
                    project_id=pid,
                    mode=mname,
                    start_slot=s,
                    end_slot=e,
                    direct_cost_nzd=dc,
                    detour_cost_nzd=tc,
                )
            )

    return WorkZoneScheduleResult(
        status=status_name,
        total_social_cost_nzd=round(tot_direct + detour_weight * tot_detour, 2),
        total_direct_cost_nzd=round(tot_direct, 2),
        total_detour_cost_nzd=round(tot_detour, 2),
        makespan_slots=makespan,
        schedule=sorted(schedule, key=lambda item: item.start_slot),
    )
