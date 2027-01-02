"""Recipe 2.5: Store-and-forward queue-balancing adaptive signal MPC + closed-loop simulation."""

import cvxpy as cp
import numpy as np
from pydantic import BaseModel


class SignalMPCResult(BaseModel):
    status: str
    green_times_s: list[float]
    predicted_final_queues_veh: list[float]
    peak_occupancy_pct: float


class MPCSimulationStep(BaseModel):
    cycle: int
    arrivals_vps: list[float]
    mpc_green_s: list[float]
    mpc_queues_veh: list[float]
    fixed_queues_veh: list[float]
    mpc_max_occ_pct: float
    fixed_max_occ_pct: float


class MPCSimulationResult(BaseModel):
    cycles: int
    total_delay_mpc_veh_cycles: float
    total_delay_fixed_veh_cycles: float
    delay_reduction_pct: float
    peak_occ_mpc_pct: float
    peak_occ_fixed_pct: float
    spillback_cycles_mpc: int
    spillback_cycles_fixed: int
    steps: list[MPCSimulationStep]


def solve_intersection_mpc_step(
    current_queues_veh: list[float],
    max_queues_veh: list[float],
    arrival_rates_vps: list[float],
    sat_flows_vps: list[float],
    cycle_length_s: float = 90.0,
    lost_time_s: float = 10.0,
    g_min_s: float = 12.0,
    horizon: int = 8,
    smooth_weight: float = 1e-4,
    spill_penalty: float = 1e4,
) -> SignalMPCResult:
    """Compute optimal green-time splits for one rolling-horizon MPC step with soft spillback slack."""
    n = len(current_queues_veh)
    q0 = np.maximum(np.asarray(current_queues_veh, dtype=float), 0.0)
    q_max = np.maximum(np.asarray(max_queues_veh, dtype=float), 1.0)
    arr = np.asarray(arrival_rates_vps, dtype=float)
    sat = np.asarray(sat_flows_vps, dtype=float)
    g_eff_total = cycle_length_s - lost_time_s
    g_nom = np.full(n, g_eff_total / n)

    x = cp.Variable((n, horizon + 1), nonneg=True)
    g = cp.Variable((n, horizon))
    s_spill = cp.Variable((n, horizon), nonneg=True)

    constraints = [x[:, 0] == q0]
    obj_terms = []

    for k in range(horizon):
        discharge = cp.multiply(sat, g[:, k])
        # Epigraph relaxation of x_{k+1} = max(0, x_k + C*arr - sat*g_k); exact at optimum
        constraints.append(x[:, k + 1] >= x[:, k] + cycle_length_s * arr - discharge)
        constraints.append(x[:, k + 1] <= q_max + s_spill[:, k])
        constraints.append(cp.sum(g[:, k]) == g_eff_total)
        constraints.append(g[:, k] >= g_min_s)

        occ = cp.multiply(1.0 / q_max, x[:, k + 1])
        obj_terms.append(cp.sum_squares(occ))
        obj_terms.append(smooth_weight * cp.sum_squares(g[:, k] - g_nom))
        obj_terms.append(spill_penalty * cp.sum(s_spill[:, k]))

    prob = cp.Problem(cp.Minimize(cp.sum(obj_terms)), constraints)
    solved = False
    for solver_backend in (cp.OSQP, cp.CLARABEL, cp.SCS):
        try:
            prob.solve(solver=solver_backend, verbose=False)
            if prob.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
                solved = True
                break
        except Exception:
            continue

    if not solved or g.value is None or x.value is None:
        return SignalMPCResult(
            status=str(prob.status),
            green_times_s=[round(float(v), 1) for v in g_nom],
            predicted_final_queues_veh=[round(float(v), 1) for v in q0],
            peak_occupancy_pct=round(float(np.max(q0 / q_max) * 100.0), 1),
        )

    g_first = np.asarray(g.value[:, 0], dtype=float)
    q_next = np.asarray(x.value[:, 1], dtype=float)
    peak_occ = float(np.max(x.value[:, 1:] / q_max[:, None]) * 100.0)

    return SignalMPCResult(
        status=str(prob.status),
        green_times_s=[round(float(v), 1) for v in g_first],
        predicted_final_queues_veh=[round(float(v), 1) for v in q_next],
        peak_occupancy_pct=round(peak_occ, 1),
    )


def simulate_intersection_mpc_horizon(
    initial_queues_veh: list[float],
    max_queues_veh: list[float],
    arrival_profile_vps: list[list[float]],
    sat_flows_vps: list[float],
    cycle_length_s: float = 90.0,
    lost_time_s: float = 10.0,
    g_min_s: float = 12.0,
    horizon: int = 6,
) -> MPCSimulationResult:
    """Closed-loop multi-cycle comparison: adaptive queue-balancing MPC vs. fixed equal split."""
    n = len(initial_queues_veh)
    q_mpc = np.asarray(initial_queues_veh, dtype=float).copy()
    q_fix = np.asarray(initial_queues_veh, dtype=float).copy()
    q_max = np.asarray(max_queues_veh, dtype=float)
    sat = np.asarray(sat_flows_vps, dtype=float)
    g_fix = np.full(n, (cycle_length_s - lost_time_s) / n)

    steps: list[MPCSimulationStep] = []
    tot_mpc = 0.0
    tot_fix = 0.0
    spill_mpc = 0
    spill_fix = 0
    peak_mpc = 0.0
    peak_fix = 0.0

    for c_idx, arr_list in enumerate(arrival_profile_vps):
        arr = np.asarray(arr_list, dtype=float)
        res = solve_intersection_mpc_step(
            current_queues_veh=q_mpc.tolist(),
            max_queues_veh=max_queues_veh,
            arrival_rates_vps=arr_list,
            sat_flows_vps=sat_flows_vps,
            cycle_length_s=cycle_length_s,
            lost_time_s=lost_time_s,
            g_min_s=g_min_s,
            horizon=horizon,
        )
        g_mpc = np.asarray(res.green_times_s, dtype=float)
        q_mpc = np.maximum(0.0, q_mpc + cycle_length_s * arr - sat * g_mpc)
        q_fix = np.maximum(0.0, q_fix + cycle_length_s * arr - sat * g_fix)

        occ_m = float(np.max(q_mpc / q_max) * 100.0)
        occ_f = float(np.max(q_fix / q_max) * 100.0)
        peak_mpc = max(peak_mpc, occ_m)
        peak_fix = max(peak_fix, occ_f)
        if np.any(q_mpc > q_max + 1e-6):
            spill_mpc += 1
        if np.any(q_fix > q_max + 1e-6):
            spill_fix += 1
        tot_mpc += float(np.sum(q_mpc))
        tot_fix += float(np.sum(q_fix))

        steps.append(
            MPCSimulationStep(
                cycle=c_idx + 1,
                arrivals_vps=[round(float(v), 3) for v in arr],
                mpc_green_s=[round(float(v), 1) for v in g_mpc],
                mpc_queues_veh=[round(float(v), 2) for v in q_mpc],
                fixed_queues_veh=[round(float(v), 2) for v in q_fix],
                mpc_max_occ_pct=round(occ_m, 1),
                fixed_max_occ_pct=round(occ_f, 1),
            )
        )

    red_pct = ((tot_fix - tot_mpc) / tot_fix) * 100.0 if tot_fix > 0 else 0.0
    return MPCSimulationResult(
        cycles=len(arrival_profile_vps),
        total_delay_mpc_veh_cycles=round(tot_mpc, 2),
        total_delay_fixed_veh_cycles=round(tot_fix, 2),
        delay_reduction_pct=round(red_pct, 1),
        peak_occ_mpc_pct=round(peak_mpc, 1),
        peak_occ_fixed_pct=round(peak_fix, 1),
        spillback_cycles_mpc=spill_mpc,
        spillback_cycles_fixed=spill_fix,
        steps=steps,
    )
