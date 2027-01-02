"""Recipe 2.12: Convex QP safety projection shield + multi-step corridor RL simulation."""

import numpy as np
from pydantic import BaseModel
from scipy.optimize import minimize


class RampShieldResult(BaseModel):
    status: str
    raw_rates_vph: list[float]
    safe_rates_vph: list[float]
    total_inflow_vph: float
    bottleneck_cap_vph: float
    intervention_norm_vph: float
    was_modified: bool


class CorridorStepRecord(BaseModel):
    step: int
    time_label: str
    upstream_vph: float
    raw_rates_vph: list[float]
    safe_rates_vph: list[float]
    raw_inflow_vph: float
    safe_inflow_vph: float
    raw_queues_veh: list[float]
    safe_queues_veh: list[float]
    intervention_norm_vph: float
    shield_triggered: bool


class ShieldedEpisodeResult(BaseModel):
    steps: int
    bottleneck_cap_vph: float
    max_ramp_queues_veh: list[float]
    unshielded_capacity_violations: int
    shielded_capacity_violations: int
    unshielded_queue_spillbacks: int
    shielded_queue_spillbacks: int
    shield_trigger_count: int
    cumulative_intervention_norm_vph: float
    mean_raw_inflow_vph: float
    mean_safe_inflow_vph: float
    records: list[CorridorStepRecord]


def project_safe_ramp_metering(
    raw_rates_vph: list[float],
    min_rates_vph: list[float],
    max_rates_vph: list[float],
    mainline_upstream_vph: float,
    bottleneck_cap_vph: float,
    tol: float = 1e-3,
) -> RampShieldResult:
    """Project an arbitrary RL/ML ramp-metering proposal onto the nearest safe plan."""
    r_raw = np.asarray(raw_rates_vph, dtype=float)
    lb = np.asarray(min_rates_vph, dtype=float)
    ub = np.asarray(max_rates_vph, dtype=float)
    max_ramp_sum = max(0.0, float(bottleneck_cap_vph) - float(mainline_upstream_vph))

    if float(np.sum(lb)) > max_ramp_sum + tol:
        return RampShieldResult(
            status="infeasible_min_rates",
            raw_rates_vph=[round(float(v), 1) for v in r_raw],
            safe_rates_vph=[],
            total_inflow_vph=round(float(mainline_upstream_vph), 1),
            bottleneck_cap_vph=round(float(bottleneck_cap_vph), 1),
            intervention_norm_vph=0.0,
            was_modified=False,
        )

    if (
        np.all(r_raw >= lb - tol)
        and np.all(r_raw <= ub + tol)
        and float(np.sum(r_raw)) <= max_ramp_sum + tol
    ):
        return RampShieldResult(
            status="pass_through",
            raw_rates_vph=[round(float(v), 1) for v in r_raw],
            safe_rates_vph=[round(float(v), 1) for v in r_raw],
            total_inflow_vph=round(float(mainline_upstream_vph + np.sum(r_raw)), 1),
            bottleneck_cap_vph=round(float(bottleneck_cap_vph), 1),
            intervention_norm_vph=0.0,
            was_modified=False,
        )

    bounds = list(zip(lb.tolist(), ub.tolist(), strict=True))

    def objective(r: np.ndarray) -> float:
        d = r - r_raw
        return 0.5 * float(np.dot(d, d))

    def gradient(r: np.ndarray) -> np.ndarray:
        return r - r_raw

    constraints = {
        "type": "ineq",
        "fun": lambda r: max_ramp_sum - float(np.sum(r)),
        "jac": lambda r: -np.ones_like(r),
    }

    x0 = np.clip(r_raw, lb, ub)
    res = minimize(
        objective, x0, jac=gradient, method="SLSQP", bounds=bounds, constraints=constraints
    )
    r_safe = np.clip(res.x, lb, ub)
    norm = float(np.linalg.norm(r_safe - r_raw))

    return RampShieldResult(
        status="projected" if res.success else str(res.message),
        raw_rates_vph=[round(float(v), 1) for v in r_raw],
        safe_rates_vph=[round(float(v), 1) for v in r_safe],
        total_inflow_vph=round(float(mainline_upstream_vph + np.sum(r_safe)), 1),
        bottleneck_cap_vph=round(float(bottleneck_cap_vph), 1),
        intervention_norm_vph=round(norm, 2),
        was_modified=norm > tol,
    )


def simulate_shielded_corridor_episode(
    upstream_demand_vph: list[float],
    raw_rl_actions_vph: list[list[float]],
    ramp_arrivals_vph: list[list[float]],
    min_rates_vph: list[float],
    max_rates_vph: list[float],
    bottleneck_cap_vph: float = 5000.0,
    max_ramp_queues_veh: tuple[float, ...] = (35.0, 35.0),
    time_labels: list[str] | None = None,
    step_minutes: float = 5.0,
) -> ShieldedEpisodeResult:
    """Multi-step motorway peak simulation comparing unshielded RL vs. QP-shielded safe RL."""
    dt_h = step_minutes / 60.0
    n_ramps = len(min_rates_vph)
    q_raw = np.zeros(n_ramps, dtype=float)
    q_safe = np.zeros(n_ramps, dtype=float)
    q_max = np.asarray(max_ramp_queues_veh, dtype=float)

    records: list[CorridorStepRecord] = []
    raw_cap_v = 0
    safe_cap_v = 0
    raw_q_v = 0
    safe_q_v = 0
    trig_cnt = 0
    cum_norm = 0.0
    sum_raw_in = 0.0
    sum_safe_in = 0.0

    for t, (up, r_raw, arr) in enumerate(
        zip(upstream_demand_vph, raw_rl_actions_vph, ramp_arrivals_vph, strict=True)
    ):
        lbl = time_labels[t] if time_labels else f"t={t}"
        r_raw_arr = np.asarray(r_raw, dtype=float)
        arr_arr = np.asarray(arr, dtype=float)

        # Effective lower bounds raise minimum discharge if a ramp queue approaches spillback
        eff_lb = [
            max(
                float(min_rates_vph[j]),
                float((q_safe[j] + arr_arr[j] * dt_h - q_max[j]) / dt_h),
            )
            for j in range(n_ramps)
        ]
        # Respect hardware max
        eff_lb = [min(eff_lb[j], float(max_rates_vph[j])) for j in range(n_ramps)]
        shield = project_safe_ramp_metering(
            raw_rates_vph=r_raw_arr.tolist(),
            min_rates_vph=eff_lb,
            max_rates_vph=max_rates_vph,
            mainline_upstream_vph=float(up),
            bottleneck_cap_vph=bottleneck_cap_vph,
        )
        r_safe_arr = np.asarray(
            shield.safe_rates_vph if shield.safe_rates_vph else eff_lb, dtype=float
        )

        # Queue dynamics (cannot discharge more vehicles than waiting + arriving)
        avail_raw = q_raw / dt_h + arr_arr
        disch_raw = np.minimum(r_raw_arr, avail_raw)
        q_raw = np.maximum(0.0, q_raw + (arr_arr - disch_raw) * dt_h)

        avail_safe = q_safe / dt_h + arr_arr
        disch_safe = np.minimum(r_safe_arr, avail_safe)
        q_safe = np.maximum(0.0, q_safe + (arr_arr - disch_safe) * dt_h)

        in_raw = float(up + np.sum(disch_raw))
        in_safe = float(up + np.sum(disch_safe))
        sum_raw_in += in_raw
        sum_safe_in += in_safe
        if in_raw > bottleneck_cap_vph + 0.5:
            raw_cap_v += 1
        if in_safe > bottleneck_cap_vph + 0.5:
            safe_cap_v += 1
        if np.any(q_raw > q_max + 0.1):
            raw_q_v += 1
        if np.any(q_safe > q_max + 0.1):
            safe_q_v += 1
        if shield.was_modified:
            trig_cnt += 1
        cum_norm += shield.intervention_norm_vph

        records.append(
            CorridorStepRecord(
                step=t,
                time_label=lbl,
                upstream_vph=round(float(up), 1),
                raw_rates_vph=[round(float(v), 1) for v in r_raw_arr],
                safe_rates_vph=[round(float(v), 1) for v in r_safe_arr],
                raw_inflow_vph=round(in_raw, 1),
                safe_inflow_vph=round(in_safe, 1),
                raw_queues_veh=[round(float(v), 1) for v in q_raw],
                safe_queues_veh=[round(float(v), 1) for v in q_safe],
                intervention_norm_vph=shield.intervention_norm_vph,
                shield_triggered=shield.was_modified,
            )
        )

    n_steps = len(records)
    return ShieldedEpisodeResult(
        steps=n_steps,
        bottleneck_cap_vph=bottleneck_cap_vph,
        max_ramp_queues_veh=list(max_ramp_queues_veh),
        unshielded_capacity_violations=raw_cap_v,
        shielded_capacity_violations=safe_cap_v,
        unshielded_queue_spillbacks=raw_q_v,
        shielded_queue_spillbacks=safe_q_v,
        shield_trigger_count=trig_cnt,
        cumulative_intervention_norm_vph=round(cum_norm, 2),
        mean_raw_inflow_vph=round(sum_raw_in / n_steps, 1),
        mean_safe_inflow_vph=round(sum_safe_in / n_steps, 1),
        records=records,
    )
