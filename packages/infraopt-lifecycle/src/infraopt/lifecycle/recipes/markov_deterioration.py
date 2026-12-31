"""Recipe 6.3: Discrete 5-state Markov deterioration projection and Value of Information (VoI)."""

import numpy as np
from pydantic import BaseModel


class MarkovProjectionResult(BaseModel):
    status: str
    horizon_years: int
    prob_poor_or_worse_by_year: list[float]
    expected_state_by_year: list[float]
    expected_annual_cost_nzd: list[float]
    cumulative_deferral_cost_nzd: float
    value_of_information_nzd: float
    inspection_recommended: bool


def project_markov_and_voi(
    initial_state_probs: list[float],
    transition_matrix: list[list[float]],
    state_annual_costs_nzd: list[float],
    action_costs_nzd: dict[str, list[float]] | None = None,
    inspection_cost_nzd: float = 2_500.0,
    horizon_years: int = 10,
) -> MarkovProjectionResult:
    """Project discrete 5-state Markov deterioration and compute Value of Inspection (VoI)."""
    s = np.asarray(initial_state_probs, dtype=float)
    s = s / np.sum(s)
    P = np.asarray(transition_matrix, dtype=float)
    c_state = np.asarray(state_annual_costs_nzd, dtype=float)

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
    if action_costs_nzd:
        action_mat = np.array(list(action_costs_nzd.values()), dtype=float)
        cost_no_insp = float(np.min(action_mat @ s))
        cost_with_insp = float(np.dot(s, np.min(action_mat, axis=0)))
        voi = max(0.0, cost_no_insp - cost_with_insp)

    return MarkovProjectionResult(
        status="ok",
        horizon_years=horizon_years,
        prob_poor_or_worse_by_year=prob_poor_plus,
        expected_state_by_year=exp_state,
        expected_annual_cost_nzd=exp_cost,
        cumulative_deferral_cost_nzd=round(sum(exp_cost), 2),
        value_of_information_nzd=round(voi, 2),
        inspection_recommended=voi > inspection_cost_nzd,
    )
