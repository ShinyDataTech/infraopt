"""Recipe 9.2: Backward Bellman Dynamic Programming and MPC forecast-error comparison."""

import numpy as np
import pandas as pd
from pydantic import BaseModel

from infraopt.recipes.storage_mpc import simulate_storage_mpc, solve_storage_mpc_step


class BellmanDPResult(BaseModel):
    horizon_years: int
    discount_rate: float
    states: list[int]
    state_labels: list[str]
    policy_table: dict[str, list[str]]
    value_function: dict[str, list[float]]
    simulated_states: list[int]
    simulated_actions: list[str]
    simulated_total_pv_cost: float


def solve_asset_renewal_dp(
    states_df: pd.DataFrame | None = None,
    horizon_years: int = 10,
    discount_rate: float = 0.05,
    start_state: int = 2,
) -> BellmanDPResult:
    """Solve finite-horizon asset renewal via exact backward Bellman induction."""
    if states_df is None:
        states_df = pd.DataFrame(
            [
                {"state": 1, "label": "New", "expected_failure_cost_dollar": 500.0, "prob_stay_do_nothing": 0.72, "prob_worsen_do_nothing": 0.28, "rehab_cost_dollar": 15000.0, "replace_cost_dollar": 85000.0},
                {"state": 2, "label": "Good", "expected_failure_cost_dollar": 2000.0, "prob_stay_do_nothing": 0.65, "prob_worsen_do_nothing": 0.35, "rehab_cost_dollar": 20000.0, "replace_cost_dollar": 85000.0},
                {"state": 3, "label": "Fair", "expected_failure_cost_dollar": 9000.0, "prob_stay_do_nothing": 0.58, "prob_worsen_do_nothing": 0.42, "rehab_cost_dollar": 28000.0, "replace_cost_dollar": 85000.0},
                {"state": 4, "label": "Poor", "expected_failure_cost_dollar": 28000.0, "prob_stay_do_nothing": 0.50, "prob_worsen_do_nothing": 0.50, "rehab_cost_dollar": 42000.0, "replace_cost_dollar": 85000.0},
                {"state": 5, "label": "Failed", "expected_failure_cost_dollar": 75000.0, "prob_stay_do_nothing": 1.00, "prob_worsen_do_nothing": 0.00, "rehab_cost_dollar": 999999.0, "replace_cost_dollar": 85000.0},
            ]
        )

    df = states_df.sort_values("state").reset_index(drop=True)
    n_s = len(df)
    states = df["state"].astype(int).tolist()
    labels = df["label"].astype(str).tolist()
    fail_cost = df["expected_failure_cost_dollar"].astype(float).tolist()
    p_stay = df["prob_stay_do_nothing"].astype(float).tolist()
    p_worse = df["prob_worsen_do_nothing"].astype(float).tolist()
    rehab_c = df["rehab_cost_dollar"].astype(float).tolist()
    repl_c = df["replace_cost_dollar"].astype(float).tolist()
    beta = 1.0 / (1.0 + float(discount_rate))

    # V[t, s_idx]: optimal expected PV cost from year t to horizon
    V = np.zeros((horizon_years + 1, n_s))
    policy: list[list[str]] = [["Do Nothing"] * n_s for _ in range(horizon_years)]

    for t in range(horizon_years - 1, -1, -1):
        for s in range(n_s):
            # Action 0: Do Nothing
            s_next_worse = min(n_s - 1, s + 1)
            q_dn = fail_cost[s] + beta * (
                p_stay[s] * V[t + 1, s] + p_worse[s] * V[t + 1, s_next_worse]
            )
            # Action 1: Rehabilitate (improves state by 1, invalid if Failed)
            if s == n_s - 1:
                q_rh = float("inf")
            else:
                s_improved = max(0, s - 1)
                q_rh = rehab_c[s] + fail_cost[s_improved] * 0.5 + beta * (
                    0.85 * V[t + 1, s_improved] + 0.15 * V[t + 1, s]
                )
            # Action 2: Replace (resets to state 0 = New)
            q_rp = repl_c[s] + beta * V[t + 1, 0]

            choices = [("Do Nothing", q_dn), ("Rehabilitate", q_rh), ("Replace", q_rp)]
            best_act, best_val = min(choices, key=lambda kv: kv[1])
            V[t, s] = best_val
            policy[t][s] = best_act

    # Deterministic expected-path simulation starting at start_state
    sim_states: list[int] = [int(start_state)]
    sim_actions: list[str] = []
    cur_idx = states.index(int(start_state))
    for t in range(horizon_years):
        act = policy[t][cur_idx]
        sim_actions.append(act)
        if act == "Replace":
            cur_idx = 0
        elif act == "Rehabilitate":
            cur_idx = max(0, cur_idx - 1)
        else:
            # Expected deterioration step if p_worse >= 0.35
            cur_idx = min(n_s - 1, cur_idx + 1) if p_worse[cur_idx] >= 0.35 else cur_idx
        sim_states.append(states[cur_idx])

    return BellmanDPResult(
        horizon_years=horizon_years,
        discount_rate=discount_rate,
        states=states,
        state_labels=labels,
        policy_table={str(labels[s]): [policy[t][s] for t in range(horizon_years)] for s in range(n_s)},
        value_function={str(labels[s]): [round(float(V[t, s]), 1) for t in range(horizon_years + 1)] for s in range(n_s)},
        simulated_states=sim_states,
        simulated_actions=sim_actions,
        simulated_total_pv_cost=round(float(V[0, states.index(int(start_state))]), 2),
    )


class MPCVsForecastErrorResult(BaseModel):
    perfect_foresight_cost: float
    rows: list[dict[str, float]]


def compare_mpc_under_forecast_error(
    soc_init_kwh: float,
    true_prices: list[float],
    loads_kw: list[float],
    noise_levels: list[float] | None = None,
    horizon: int = 12,
    seed: int = 42,
    **kwargs,
) -> MPCVsForecastErrorResult:
    """Compare static open-loop schedule vs. rolling-horizon MPC across forecast noise levels."""
    levels = noise_levels or [0.0, 0.10, 0.20, 0.35]
    rng = np.random.default_rng(seed)
    p_true = np.asarray(true_prices, dtype=float)
    dt_h = float(kwargs.get("dt_h", 1.0))
    eta_c = float(kwargs.get("eta_c", 0.95))
    eta_d = float(kwargs.get("eta_d", 0.95))

    perf = simulate_storage_mpc(soc_init_kwh, true_prices, loads_kw, horizon=len(true_prices), **kwargs)
    rows: list[dict[str, float]] = []

    for sigma in levels:
        noise = rng.normal(0.0, sigma, size=len(p_true))
        # Open-loop uses noisy forecast once at t=0
        ol_forecast = np.clip(p_true * (1.0 + noise), 0.02, 2.0).tolist()
        ol_res = simulate_storage_mpc(soc_init_kwh, ol_forecast, loads_kw, horizon=len(p_true), **kwargs)
        ol_true_cost = sum(
            true_prices[t] * (loads_kw[t] + ol_res.charge_kw[t] - ol_res.discharge_kw[t]) * dt_h
            for t in range(len(p_true))
        )

        # Rolling MPC re-observes current price and shrinks forecast error near t
        soc = float(soc_init_kwh)
        mpc_true_cost = 0.0
        for t in range(len(p_true)):
            end = min(t + horizon, len(p_true))
            f_slice = []
            for k in range(t, end):
                # Error grows with lead time (k - t)
                if k == t:
                    f_slice.append(float(p_true[k]))
                else:
                    lead_scale = min(1.0, (k - t) / max(1, horizon - 1))
                    f_slice.append(float(np.clip(p_true[k] * (1.0 + noise[k] * lead_scale), 0.02, 2.0)))
            p_ch, p_dis, _ = solve_storage_mpc_step(soc, f_slice, loads_kw[t:end], **kwargs)
            mpc_true_cost += true_prices[t] * (loads_kw[t] + p_ch - p_dis) * dt_h
            soc = soc + dt_h * (eta_c * p_ch - p_dis / eta_d)

        rows.append(
            {
                "noise_pct": round(sigma * 100.0, 1),
                "open_loop_cost_dollar": round(ol_true_cost, 2),
                "rolling_mpc_cost_dollar": round(mpc_true_cost, 2),
                "mpc_savings_vs_open_loop": round(ol_true_cost - mpc_true_cost, 2),
                "regret_vs_perfect_dollar": round(mpc_true_cost - perf.total_cost_dollar, 2),
            }
        )

    return MPCVsForecastErrorResult(
        perfect_foresight_cost=perf.total_cost_dollar,
        rows=rows,
    )
