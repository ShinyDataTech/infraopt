"""Recipe 6.3 & 6.3b: Discrete 5-state Markov deterioration, VoI & renewal policy sweeps."""

import numpy as np
from pydantic import BaseModel


class MarkovProjectionResult(BaseModel):
    status: str
    horizon_years: int
    prob_poor_or_worse_by_year: list[float]
    expected_state_by_year: list[float]
    expected_annual_cost_dollar: list[float]
    cumulative_deferral_cost_dollar: float
    value_of_information_dollar: float
    inspection_recommended: bool


class VoIUncertaintyPoint(BaseModel):
    prior_split_label: str
    prob_good: float
    prob_poor: float
    value_of_information_dollar: float
    net_gain_at_base_cost_dollar: float
    recommended: bool


class RenewalPolicyPoint(BaseModel):
    policy_name: str
    trigger_state: int
    cumulative_cost_dollar: float
    final_expected_state: float
    final_prob_poor_plus: float


class MarkovSensitivityReport(BaseModel):
    base_projection: MarkovProjectionResult
    state_distribution_by_year: list[list[float]]
    voi_uncertainty_sweep: list[VoIUncertaintyPoint]
    renewal_policies: list[RenewalPolicyPoint]


def project_markov_and_voi(
    initial_state_probs: list[float],
    transition_matrix: list[list[float]],
    state_annual_costs_dollar: list[float],
    action_costs_dollar: dict[str, list[float]] | None = None,
    inspection_cost_dollar: float = 2_500.0,
    horizon_years: int = 10,
) -> MarkovProjectionResult:
    """Project discrete 5-state Markov deterioration and compute Value of Inspection (VoI)."""
    s = np.asarray(initial_state_probs, dtype=float)
    s = s / np.sum(s)
    P = np.asarray(transition_matrix, dtype=float)
    c_state = np.asarray(state_annual_costs_dollar, dtype=float)

    n_states = len(s)
    if P.shape != (n_states, n_states):
        raise ValueError(f"Transition matrix must be {n_states}x{n_states}, got {P.shape}.")
    if not np.allclose(P.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("Every row of transition_matrix must sum to 1.0.")

    state_indices = np.arange(1, n_states + 1, dtype=float)
    prob_poor_plus: list[float] = []
    exp_state: list[float] = []
    exp_cost: list[float] = []

    curr = s.copy()
    for _ in range(horizon_years):
        curr = curr @ P
        p_poor = float(np.sum(curr[3:])) if n_states >= 4 else float(curr[-1])
        prob_poor_plus.append(round(p_poor, 4))
        exp_state.append(round(float(np.dot(curr, state_indices)), 3))
        exp_cost.append(round(float(np.dot(curr, c_state)), 2))

    voi = 0.0
    if action_costs_dollar:
        action_mat = np.array(list(action_costs_dollar.values()), dtype=float)
        cost_no_insp = float(np.min(action_mat @ s))
        cost_with_insp = float(np.dot(s, np.min(action_mat, axis=0)))
        voi = max(0.0, cost_no_insp - cost_with_insp)

    return MarkovProjectionResult(
        status="ok",
        horizon_years=horizon_years,
        prob_poor_or_worse_by_year=prob_poor_plus,
        expected_state_by_year=exp_state,
        expected_annual_cost_dollar=exp_cost,
        cumulative_deferral_cost_dollar=round(sum(exp_cost), 2),
        value_of_information_dollar=round(voi, 2),
        inspection_recommended=voi > inspection_cost_dollar,
    )


def sweep_markov_voi_and_renewal_policy(
    initial_state_probs: list[float],
    transition_matrix: list[list[float]],
    state_annual_costs_dollar: list[float],
    action_costs_dollar: dict[str, list[float]],
    inspection_cost_dollar: float = 2_500.0,
    renew_cost_dollar: float = 8_000.0,
    horizon_years: int = 12,
) -> MarkovSensitivityReport:
    """Recipe 6.3b: Track 5-state evolution, VoI uncertainty bell curve & renewal trigger policies."""
    base = project_markov_and_voi(
        initial_state_probs=initial_state_probs,
        transition_matrix=transition_matrix,
        state_annual_costs_dollar=state_annual_costs_dollar,
        action_costs_dollar=action_costs_dollar,
        inspection_cost_dollar=inspection_cost_dollar,
        horizon_years=horizon_years,
    )

    P = np.asarray(transition_matrix, dtype=float)
    s0 = np.asarray(initial_state_probs, dtype=float)
    s0 = s0 / np.sum(s0)
    dist: list[list[float]] = [np.round(s0, 4).tolist()]
    curr = s0.copy()
    for _ in range(horizon_years):
        curr = curr @ P
        dist.append(np.round(curr, 4).tolist())

    action_mat = np.array(list(action_costs_dollar.values()), dtype=float)
    voi_sweep: list[VoIUncertaintyPoint] = []
    for p_good in (0.0, 0.1, 0.25, 0.4, 0.5, 0.65, 0.8, 0.9, 1.0):
        p_poor = 1.0 - p_good
        s_test = np.array([0.0, p_good, 0.0, p_poor, 0.0])
        c_no = float(np.min(action_mat @ s_test))
        c_yes = float(np.dot(s_test, np.min(action_mat, axis=0)))
        voi_val = max(0.0, c_no - c_yes)
        voi_sweep.append(
            VoIUncertaintyPoint(
                prior_split_label=f"{int(p_good*100)}/{int(p_poor*100)}",
                prob_good=round(p_good, 2),
                prob_poor=round(p_poor, 2),
                value_of_information_dollar=round(voi_val, 2),
                net_gain_at_base_cost_dollar=round(voi_val - inspection_cost_dollar, 2),
                recommended=voi_val > inspection_cost_dollar,
            )
        )

    c_vec = np.asarray(state_annual_costs_dollar, dtype=float)
    state_idx = np.arange(1, len(s0) + 1, dtype=float)
    policies: list[RenewalPolicyPoint] = []
    for name, trig in [("Do Nothing (Run-to-Fail)", 6), ("Renew at State 5", 5), ("Renew at State 4+", 4), ("Renew at State 3+", 3)]:
        P_pol = P.copy()
        if trig <= len(s0):
            for st in range(trig - 1, len(s0)):
                P_pol[st, :] = 0.0
                P_pol[st, 0] = 1.0
        v = s0.copy()
        tot_cost = 0.0
        for _ in range(horizon_years):
            renew_prob = float(np.sum(v[trig - 1 :])) if trig <= len(s0) else 0.0
            v = v @ P_pol
            tot_cost += float(np.dot(v, c_vec)) + renew_prob * renew_cost_dollar
        policies.append(
            RenewalPolicyPoint(
                policy_name=name,
                trigger_state=trig,
                cumulative_cost_dollar=round(tot_cost, 2),
                final_expected_state=round(float(np.dot(v, state_idx)), 3),
                final_prob_poor_plus=round(float(np.sum(v[3:])), 4),
            )
        )

    return MarkovSensitivityReport(
        base_projection=base,
        state_distribution_by_year=dist,
        voi_uncertainty_sweep=voi_sweep,
        renewal_policies=policies,
    )
