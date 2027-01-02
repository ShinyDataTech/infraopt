"""Recipe 3.12: Convex QP pressure-safe projection shield + 24-hour RL pump simulation."""

import numpy as np
from pydantic import BaseModel
from scipy.optimize import minimize


class PressureShieldResult(BaseModel):
    status: str
    raw_flows_m3h: list[float]
    safe_flows_m3h: list[float]
    total_flow_m3h: float
    min_required_m3h: float
    max_allowed_m3h: float
    intervention_norm_m3h: float
    was_modified: bool


class WaterShieldStepRecord(BaseModel):
    hour: int
    time_label: str
    demand_m3h: float
    raw_flows_m3h: list[float]
    safe_flows_m3h: list[float]
    raw_total_m3h: float
    safe_total_m3h: float
    min_required_m3h: float
    raw_tank_m3: float
    safe_tank_m3: float
    intervention_norm_m3h: float
    shield_triggered: bool


class WaterShieldEpisodeResult(BaseModel):
    hours: int
    v_min_m3: float
    v_max_m3: float
    unshielded_pressure_violations: int
    shielded_pressure_violations: int
    unshielded_tank_violations: int
    shielded_tank_violations: int
    shield_trigger_count: int
    cumulative_intervention_norm_m3h: float
    records: list[WaterShieldStepRecord]


def project_safe_pump_flows(
    raw_flows_m3h: list[float],
    min_flows_m3h: list[float],
    max_flows_m3h: list[float],
    station_min_total_m3h: float,
    station_max_total_m3h: float,
    tol: float = 1e-3,
) -> PressureShieldResult:
    """Project an arbitrary RL/ML pump-flow proposal onto the nearest pressure-safe plan."""
    q_raw = np.asarray(raw_flows_m3h, dtype=float)
    lb = np.asarray(min_flows_m3h, dtype=float)
    ub = np.asarray(max_flows_m3h, dtype=float)
    raw_sum = float(np.sum(q_raw))

    if float(np.sum(ub)) < station_min_total_m3h - tol or float(np.sum(lb)) > station_max_total_m3h + tol:
        return PressureShieldResult(
            status="infeasible_bounds",
            raw_flows_m3h=[round(float(v), 2) for v in q_raw],
            safe_flows_m3h=[],
            total_flow_m3h=0.0,
            min_required_m3h=round(float(station_min_total_m3h), 2),
            max_allowed_m3h=round(float(station_max_total_m3h), 2),
            intervention_norm_m3h=0.0,
            was_modified=False,
        )

    if (
        np.all(q_raw >= lb - tol)
        and np.all(q_raw <= ub + tol)
        and station_min_total_m3h - tol <= raw_sum <= station_max_total_m3h + tol
    ):
        return PressureShieldResult(
            status="pass_through",
            raw_flows_m3h=[round(float(v), 2) for v in q_raw],
            safe_flows_m3h=[round(float(v), 2) for v in q_raw],
            total_flow_m3h=round(raw_sum, 2),
            min_required_m3h=round(float(station_min_total_m3h), 2),
            max_allowed_m3h=round(float(station_max_total_m3h), 2),
            intervention_norm_m3h=0.0,
            was_modified=False,
        )

    bounds = list(zip(lb.tolist(), ub.tolist(), strict=True))

    def objective(q: np.ndarray) -> float:
        d = q - q_raw
        return 0.5 * float(np.dot(d, d))

    def gradient(q: np.ndarray) -> np.ndarray:
        return q - q_raw

    constraints = [
        {
            "type": "ineq",
            "fun": lambda q: float(np.sum(q)) - float(station_min_total_m3h),
            "jac": lambda q: np.ones_like(q),
        },
        {
            "type": "ineq",
            "fun": lambda q: float(station_max_total_m3h) - float(np.sum(q)),
            "jac": lambda q: -np.ones_like(q),
        },
    ]

    x0 = np.clip(q_raw, lb, ub)
    res = minimize(
        objective, x0, jac=gradient, method="SLSQP", bounds=bounds, constraints=constraints
    )
    q_safe = np.clip(res.x, lb, ub)
    norm = float(np.linalg.norm(q_safe - q_raw))

    return PressureShieldResult(
        status="projected" if res.success else str(res.message),
        raw_flows_m3h=[round(float(v), 2) for v in q_raw],
        safe_flows_m3h=[round(float(v), 2) for v in q_safe],
        total_flow_m3h=round(float(np.sum(q_safe)), 2),
        min_required_m3h=round(float(station_min_total_m3h), 2),
        max_allowed_m3h=round(float(station_max_total_m3h), 2),
        intervention_norm_m3h=round(norm, 2),
        was_modified=norm > tol,
    )


def simulate_pressure_shield_episode(
    demands_m3h: list[float],
    raw_rl_flows_m3h: list[list[float]],
    min_pump_m3h: list[float],
    max_pump_m3h: list[float],
    v_init_m3: float = 550.0,
    v_min_m3: float = 250.0,
    v_max_m3: float = 1100.0,
    pressure_floor_ratio: float = 0.65,
    station_min_floor_m3h: float = 65.0,
    station_max_m3h: float = 215.0,
    time_labels: list[str] | None = None,
) -> WaterShieldEpisodeResult:
    """24-hour closed-loop comparison: unshielded aggressive RL vs. QP-shielded safe RL."""
    v_raw = float(v_init_m3)
    v_safe = float(v_init_m3)
    raw_p_viol = 0
    safe_p_viol = 0
    raw_t_viol = 0
    safe_t_viol = 0
    trig_cnt = 0
    cum_norm = 0.0
    records: list[WaterShieldStepRecord] = []

    for h, (dem, r_raw) in enumerate(zip(demands_m3h, raw_rl_flows_m3h, strict=True)):
        lbl = time_labels[h] if time_labels else f"{h:02d}:00"
        min_for_pressure = max(station_min_floor_m3h, float(dem) * pressure_floor_ratio)
        min_for_tank = float(dem) + (v_min_m3 - v_safe)
        max_for_tank = float(dem) + (v_max_m3 - v_safe)

        eff_min = min(station_max_m3h, max(min_for_pressure, min_for_tank))
        eff_max = max(eff_min, min(station_max_m3h, max_for_tank))

        shield = project_safe_pump_flows(
            raw_flows_m3h=r_raw,
            min_flows_m3h=min_pump_m3h,
            max_flows_m3h=max_pump_m3h,
            station_min_total_m3h=eff_min,
            station_max_total_m3h=eff_max,
        )
        q_safe = shield.safe_flows_m3h if shield.safe_flows_m3h else min_pump_m3h
        tot_raw = float(sum(r_raw))
        tot_safe = float(sum(q_safe))

        v_raw_next = v_raw + tot_raw - float(dem)
        v_safe_next = v_safe + tot_safe - float(dem)

        if tot_raw < min_for_pressure - 0.5:
            raw_p_viol += 1
        if tot_safe < min_for_pressure - 0.5:
            safe_p_viol += 1
        if v_raw_next < v_min_m3 - 0.5 or v_raw_next > v_max_m3 + 0.5:
            raw_t_viol += 1
        if v_safe_next < v_min_m3 - 0.5 or v_safe_next > v_max_m3 + 0.5:
            safe_t_viol += 1
        if shield.was_modified:
            trig_cnt += 1
        cum_norm += shield.intervention_norm_m3h

        v_raw = v_raw_next
        v_safe = v_safe_next
        records.append(
            WaterShieldStepRecord(
                hour=h,
                time_label=lbl,
                demand_m3h=round(float(dem), 1),
                raw_flows_m3h=[round(float(x), 2) for x in r_raw],
                safe_flows_m3h=[round(float(x), 2) for x in q_safe],
                raw_total_m3h=round(tot_raw, 2),
                safe_total_m3h=round(tot_safe, 2),
                min_required_m3h=round(eff_min, 2),
                raw_tank_m3=round(v_raw, 1),
                safe_tank_m3=round(v_safe, 1),
                intervention_norm_m3h=shield.intervention_norm_m3h,
                shield_triggered=shield.was_modified,
            )
        )

    return WaterShieldEpisodeResult(
        hours=len(records),
        v_min_m3=v_min_m3,
        v_max_m3=v_max_m3,
        unshielded_pressure_violations=raw_p_viol,
        shielded_pressure_violations=safe_p_viol,
        unshielded_tank_violations=raw_t_viol,
        shielded_tank_violations=safe_t_viol,
        shield_trigger_count=trig_cnt,
        cumulative_intervention_norm_m3h=round(cum_norm, 2),
        records=records,
    )
