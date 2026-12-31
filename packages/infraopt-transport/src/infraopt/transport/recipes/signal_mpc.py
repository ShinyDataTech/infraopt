"""Recipe 2.5: Store-and-forward queue-balancing adaptive signal MPC (CVXPY)."""

import cvxpy as cp
import numpy as np
from pydantic import BaseModel


class SignalMPCResult(BaseModel):
    status: str
    green_times_s: list[float]
    predicted_final_queues_veh: list[float]
    peak_occupancy_pct: float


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
        constraints.append(x[:, k + 1] == x[:, k] + cycle_length_s * arr - discharge)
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
