"""Recipe 2.10: Multi-mode work-zone scheduling + UE detour-coupled Pareto analysis."""

import pandas as pd
from ortools.sat.python import cp_model
from pydantic import BaseModel

from infraopt.transport.recipes.traffic_assignment import solve_traffic_assignment


class ScheduledWorkZone(BaseModel):
    project_id: str
    mode: str
    start_slot: int
    end_slot: int
    direct_cost_dollar: float
    detour_cost_dollar: float


class WorkZoneScheduleResult(BaseModel):
    status: str
    total_social_cost_dollar: float
    total_direct_cost_dollar: float
    total_detour_cost_dollar: float
    makespan_slots: int
    schedule: list[ScheduledWorkZone]


class WorkZoneDetourParetoPoint(BaseModel):
    detour_weight: float
    status: str
    total_direct_cost_dollar: float
    total_detour_cost_dollar: float
    total_social_cost_dollar: float
    makespan_slots: int
    weekend_modes_chosen: int
    night_modes_chosen: int


class WorkZoneDisruptionImpact(BaseModel):
    project_id: str
    mode: str
    affected_link: str
    cap_factor: float
    base_ue_vht: float
    closure_ue_vht: float
    extra_vht_per_hour: float
    derived_detour_cost_dollar: float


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
        direct_c = float(row.direct_cost_dollar)
        detour_c = float(row.detour_cost_dollar)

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
            total_social_cost_dollar=0.0,
            total_direct_cost_dollar=0.0,
            total_detour_cost_dollar=0.0,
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
            dc = float(row.direct_cost_dollar)
            tc = float(row.detour_cost_dollar)
            tot_direct += dc
            tot_detour += tc
            makespan = max(makespan, e)
            schedule.append(
                ScheduledWorkZone(
                    project_id=pid,
                    mode=mname,
                    start_slot=s,
                    end_slot=e,
                    direct_cost_dollar=dc,
                    detour_cost_dollar=tc,
                )
            )

    return WorkZoneScheduleResult(
        status=status_name,
        total_social_cost_dollar=round(tot_direct + detour_weight * tot_detour, 2),
        total_direct_cost_dollar=round(tot_direct, 2),
        total_detour_cost_dollar=round(tot_detour, 2),
        makespan_slots=makespan,
        schedule=sorted(schedule, key=lambda item: item.start_slot),
    )


def evaluate_workzone_rerouting_impact(
    links_df: pd.DataFrame,
    od_df: pd.DataFrame,
    modes_df: pd.DataFrame,
    conflict_pairs: list[tuple[str, str]],
    max_concurrent_crews: int = 2,
    horizon_slots: int = 24,
    vot_dollar_per_h: float = 28.0,
    hours_per_slot: float = 6.0,
    detour_weights: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0),
) -> tuple[list[WorkZoneDisruptionImpact], list[WorkZoneDetourParetoPoint]]:
    """Couple UE traffic assignment detour cost with CP-SAT work-zone scheduling."""
    base_ue = solve_traffic_assignment(links_df, od_df, mode="UE")
    impacts: list[WorkZoneDisruptionImpact] = []
    if "affected_link" in modes_df.columns and "cap_factor" in modes_df.columns:
        for row in modes_df.itertuples(index=False):
            lid = str(row.affected_link)
            cf = float(row.cap_factor)
            mod_links = links_df.copy()
            mod_links.loc[mod_links["link_id"].astype(str) == lid, "capacity_vph"] *= cf
            cl_ue = solve_traffic_assignment(mod_links, od_df, mode="UE")
            extra_vht = max(0.0, cl_ue.total_vht - base_ue.total_vht)
            derived = extra_vht * hours_per_slot * int(row.duration_slots) * vot_dollar_per_h
            impacts.append(
                WorkZoneDisruptionImpact(
                    project_id=str(row.project_id),
                    mode=str(row.mode),
                    affected_link=lid,
                    cap_factor=cf,
                    base_ue_vht=base_ue.total_vht,
                    closure_ue_vht=cl_ue.total_vht,
                    extra_vht_per_hour=round(extra_vht, 2),
                    derived_detour_cost_dollar=round(derived, 2),
                )
            )

    pareto: list[WorkZoneDetourParetoPoint] = []
    for w in detour_weights:
        res = solve_workzone_schedule(
            modes_df,
            conflict_pairs=conflict_pairs,
            max_concurrent_crews=max_concurrent_crews,
            horizon_slots=horizon_slots,
            detour_weight=float(w),
        )
        wk = sum(1 for s in res.schedule if "weekend" in s.mode)
        nt = sum(1 for s in res.schedule if "night" in s.mode)
        pareto.append(
            WorkZoneDetourParetoPoint(
                detour_weight=float(w),
                status=res.status,
                total_direct_cost_dollar=res.total_direct_cost_dollar,
                total_detour_cost_dollar=res.total_detour_cost_dollar,
                total_social_cost_dollar=res.total_social_cost_dollar,
                makespan_slots=res.makespan_slots,
                weekend_modes_chosen=wk,
                night_modes_chosen=nt,
            )
        )
    return impacts, pareto
