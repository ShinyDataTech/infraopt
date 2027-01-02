"""Recipe 3.6: Receding-horizon tank level MPC vs. rule-based hysteresis & forecast noise."""

import numpy as np
from pydantic import BaseModel
from scipy.optimize import linprog


class TankMPCResult(BaseModel):
    status: str
    total_energy_cost_dollar: float
    min_tank_volume_m3: float
    max_tank_volume_m3: float
    tank_volume_m3: list[float]
    pump_flow_m3h: list[float]


class TankMPCComparisonResult(BaseModel):
    mpc_perfect: TankMPCResult
    mpc_noisy: TankMPCResult
    rule_based_cost_dollar: float
    rule_based_min_vol_m3: float
    rule_based_max_vol_m3: float
    rule_based_volumes_m3: list[float]
    rule_based_flows_m3h: list[float]
    perfect_savings_pct: float
    noisy_savings_pct: float


def solve_tank_mpc_step(
    v_init_m3: float,
    tariff_forecast: list[float],
    demand_forecast_m3h: list[float],
    v_min_m3: float = 200.0,
    v_max_m3: float = 1200.0,
    v_target_m3: float = 600.0,
    q_max_m3h: float = 220.0,
    kwh_per_m3: float = 0.45,
    dt_h: float = 1.0,
    reserve_slack_penalty: float = 500.0,
) -> tuple[float, list[float]]:
    """Solve one receding-horizon tank MPC window with soft reserve slack."""
    H = len(tariff_forecast)
    prices = np.asarray(tariff_forecast, dtype=float)
    demands = np.asarray(demand_forecast_m3h, dtype=float)

    c = np.concatenate(
        [
            prices * kwh_per_m3 * dt_h,
            np.full(H, reserve_slack_penalty),
            np.full(H, reserve_slack_penalty),
            np.array([reserve_slack_penalty * 0.5]),
        ]
    )
    bounds = [(0.0, q_max_m3h)] * H + [(0.0, None)] * (2 * H + 1)

    L = np.tril(np.ones((H, H))) * dt_h
    eye_H = np.eye(H)
    zeros_H = np.zeros((H, H))
    zero_col = np.zeros((H, 1))
    cum_demand = np.cumsum(demands) * dt_h

    A_hi = np.hstack([L, zeros_H, -eye_H, zero_col])
    b_hi = v_max_m3 - v_init_m3 + cum_demand

    A_lo = np.hstack([-L, -eye_H, zeros_H, zero_col])
    b_lo = v_init_m3 - v_min_m3 - cum_demand

    A_term = np.hstack([-L[-1:, :], np.zeros((1, 2 * H)), np.array([[-1.0]])])
    b_term = np.array([v_init_m3 - v_target_m3 - cum_demand[-1]])

    A_ub = np.vstack([A_hi, A_lo, A_term])
    b_ub = np.concatenate([b_hi, b_lo, b_term])

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        q_safe = float(np.clip(demands[0], 0.0, q_max_m3h))
        return q_safe, [float(v_init_m3)] * H

    q_opt = res.x[:H]
    v_traj = v_init_m3 + L @ q_opt - cum_demand
    return float(q_opt[0]), v_traj.tolist()


def simulate_tank_mpc(
    v_init_m3: float,
    tariffs: list[float],
    actual_demands_m3h: list[float],
    horizon: int = 24,
    forecast_demands_m3h: list[float] | None = None,
    **kwargs,
) -> TankMPCResult:
    """Run a full closed-loop rolling-horizon tank MPC simulation."""
    v = float(v_init_m3)
    v_hist: list[float] = [round(v, 1)]
    q_hist: list[float] = []
    tot_cost = 0.0
    dt_h = float(kwargs.get("dt_h", 1.0))
    kwh_per_m3 = float(kwargs.get("kwh_per_m3", 0.45))
    fcst = forecast_demands_m3h if forecast_demands_m3h is not None else actual_demands_m3h

    for t in range(len(tariffs)):
        end = min(t + horizon, len(tariffs))
        q_cmd, _ = solve_tank_mpc_step(
            v_init_m3=v,
            tariff_forecast=tariffs[t:end],
            demand_forecast_m3h=fcst[t:end],
            **kwargs,
        )
        q_hist.append(round(q_cmd, 2))
        tot_cost += tariffs[t] * kwh_per_m3 * q_cmd * dt_h
        v = v + (q_cmd - actual_demands_m3h[t]) * dt_h
        v_hist.append(round(v, 1))

    return TankMPCResult(
        status="optimal",
        total_energy_cost_dollar=round(tot_cost, 2),
        min_tank_volume_m3=round(min(v_hist), 1),
        max_tank_volume_m3=round(max(v_hist), 1),
        tank_volume_m3=v_hist,
        pump_flow_m3h=q_hist,
    )


def compare_tank_mpc_vs_rule_based(
    v_init_m3: float,
    tariffs: list[float],
    actual_demands_m3h: list[float],
    low_trigger_m3: float = 420.0,
    high_trigger_m3: float = 950.0,
    v_min_m3: float = 200.0,
    v_max_m3: float = 1200.0,
    v_target_m3: float = 600.0,
    q_max_m3h: float = 220.0,
    kwh_per_m3: float = 0.45,
    horizon: int = 12,
    forecast_bias_pct: float = 10.0,
) -> TankMPCComparisonResult:
    """Compare rule-based SCADA hysteresis vs. receding-horizon MPC (perfect & biased forecast)."""
    mpc_perf = simulate_tank_mpc(
        v_init_m3=v_init_m3,
        tariffs=tariffs,
        actual_demands_m3h=actual_demands_m3h,
        horizon=horizon,
        v_min_m3=v_min_m3,
        v_max_m3=v_max_m3,
        v_target_m3=v_target_m3,
        q_max_m3h=q_max_m3h,
        kwh_per_m3=kwh_per_m3,
    )
    noisy_fcst = [d * (1.0 + forecast_bias_pct / 100.0 * (1.0 if i % 2 == 0 else -0.5)) for i, d in enumerate(actual_demands_m3h)]
    mpc_noisy = simulate_tank_mpc(
        v_init_m3=v_init_m3,
        tariffs=tariffs,
        actual_demands_m3h=actual_demands_m3h,
        forecast_demands_m3h=noisy_fcst,
        horizon=horizon,
        v_min_m3=v_min_m3,
        v_max_m3=v_max_m3,
        v_target_m3=v_target_m3,
        q_max_m3h=q_max_m3h,
        kwh_per_m3=kwh_per_m3,
    )

    # Classic SCADA hysteresis rule (tariff-blind)
    v = float(v_init_m3)
    pump_on = False
    rb_vols = [round(v, 1)]
    rb_flows: list[float] = []
    rb_cost = 0.0
    for t, dem in enumerate(actual_demands_m3h):
        if v <= low_trigger_m3:
            pump_on = True
        elif v >= high_trigger_m3:
            pump_on = False
        q_cmd = q_max_m3h if pump_on else 0.0
        # Prevent physical overflow/empty
        if v + q_cmd - dem > v_max_m3:
            q_cmd = max(0.0, v_max_m3 - v + dem)
        if v + q_cmd - dem < v_min_m3:
            q_cmd = min(q_max_m3h, v_min_m3 - v + dem)
        rb_flows.append(round(q_cmd, 2))
        rb_cost += tariffs[t] * kwh_per_m3 * q_cmd
        v = v + q_cmd - dem
        rb_vols.append(round(v, 1))

    perf_pct = ((rb_cost - mpc_perf.total_energy_cost_dollar) / rb_cost) * 100.0 if rb_cost > 0 else 0.0
    noisy_pct = ((rb_cost - mpc_noisy.total_energy_cost_dollar) / rb_cost) * 100.0 if rb_cost > 0 else 0.0
    return TankMPCComparisonResult(
        mpc_perfect=mpc_perf,
        mpc_noisy=mpc_noisy,
        rule_based_cost_dollar=round(rb_cost, 2),
        rule_based_min_vol_m3=round(min(rb_vols), 1),
        rule_based_max_vol_m3=round(max(rb_vols), 1),
        rule_based_volumes_m3=rb_vols,
        rule_based_flows_m3h=rb_flows,
        perfect_savings_pct=round(perf_pct, 1),
        noisy_savings_pct=round(noisy_pct, 1),
    )
