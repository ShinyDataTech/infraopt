"""Recipe 5.11: Two-stage stochastic weather dispatch LP for smart buildings."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class StochasticWeatherResult(BaseModel):
    status: str
    committed_precharge_kwh_th: float
    expected_total_cost_nzd: float
    expected_peak_topup_kwh_th: float
    expected_discomfort_kwh_th: float
    deterministic_avg_precharge_kwh_th: float
    vss_savings_nzd: float


def solve_stochastic_building_dispatch(
    scenarios_df: pd.DataFrame,
    base_cost_nzd_kwh_th: float = 0.06,
    peak_topup_cost_nzd_kwh_th: float = 0.28,
    discomfort_penalty_nzd_kwh_th: float = 2.50,
    max_precharge_kwh_th: float = 400.0,
    max_peak_topup_kwh_th: float = 250.0,
    solver_cfg: SolverConfig | None = None,
) -> StochasticWeatherResult:
    """Optimize off-peak thermal pre-charging across cold-snap, mild, and heatwave scenarios."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    scens = scenarios_df[scenarios_df["prob"].astype(float) > 0.0].copy()
    scens["prob"] = scens["prob"].astype(float) / float(scens["prob"].astype(float).sum())
    w_ids = list(range(len(scens)))
    prob = scens["prob"].tolist()
    demand_th = scens["thermal_demand_kwh"].astype(float).tolist()

    model = pyo.ConcreteModel()
    model.W = pyo.Set(initialize=w_ids)
    model.x = pyo.Var(bounds=(0.0, max_precharge_kwh_th))
    model.y = pyo.Var(model.W, bounds=(0.0, max_peak_topup_kwh_th))
    model.s = pyo.Var(model.W, domain=pyo.NonNegativeReals)

    model.obj = pyo.Objective(
        expr=base_cost_nzd_kwh_th * model.x
        + sum(
            prob[w]
            * (
                peak_topup_cost_nzd_kwh_th * model.y[w]
                + discomfort_penalty_nzd_kwh_th * model.s[w]
            )
            for w in model.W
        ),
        sense=pyo.minimize,
    )
    model.balance = pyo.Constraint(
        model.W, rule=lambda m, w: m.x + m.y[w] + m.s[w] >= demand_th[w]
    )

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return StochasticWeatherResult(
            status=meta.termination,
            committed_precharge_kwh_th=0.0,
            expected_total_cost_nzd=0.0,
            expected_peak_topup_kwh_th=0.0,
            expected_discomfort_kwh_th=0.0,
            deterministic_avg_precharge_kwh_th=0.0,
            vss_savings_nzd=0.0,
        )

    x_opt = float(pyo.value(model.x))
    rp_cost = float(pyo.value(model.obj))
    exp_topup = sum(prob[w] * float(pyo.value(model.y[w])) for w in model.W)
    exp_disc = sum(prob[w] * float(pyo.value(model.s[w])) for w in model.W)

    mean_demand = sum(prob[w] * demand_th[w] for w in w_ids)
    x_det = min(max_precharge_kwh_th, mean_demand)
    eev_cost = base_cost_nzd_kwh_th * x_det
    for w in w_ids:
        rem = max(0.0, demand_th[w] - x_det)
        y_use = min(rem, max_peak_topup_kwh_th)
        s_use = max(0.0, rem - y_use)
        eev_cost += prob[w] * (
            peak_topup_cost_nzd_kwh_th * y_use + discomfort_penalty_nzd_kwh_th * s_use
        )

    return StochasticWeatherResult(
        status=meta.termination,
        committed_precharge_kwh_th=round(x_opt, 2),
        expected_total_cost_nzd=round(rp_cost, 2),
        expected_peak_topup_kwh_th=round(exp_topup, 2),
        expected_discomfort_kwh_th=round(exp_disc, 2),
        deterministic_avg_precharge_kwh_th=round(x_det, 2),
        vss_savings_nzd=round(max(0.0, eev_cost - rp_cost), 2),
    )
