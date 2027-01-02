"""Recipes 5.11 & 5.11b: Two-stage stochastic weather dispatch LP, VSS/EVPI & CVaR frontier."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class WeatherScenarioOutcome(BaseModel):
    scenario_id: str
    prob: float
    thermal_demand_kwh: float
    peak_topup_kwh_th: float
    discomfort_kwh_th: float
    scenario_cost_dollar: float


class StochasticWeatherResult(BaseModel):
    status: str
    committed_precharge_kwh_th: float
    expected_total_cost_dollar: float
    eev_cost_dollar: float
    wait_and_see_cost_dollar: float
    expected_peak_topup_kwh_th: float
    expected_discomfort_kwh_th: float
    deterministic_avg_precharge_kwh_th: float
    vss_savings_dollar: float
    evpi_dollar: float
    scenario_outcomes: list[WeatherScenarioOutcome]


class CVaRWeatherResult(BaseModel):
    status: str
    alpha: float
    risk_weight: float
    committed_precharge_kwh_th: float
    expected_cost_dollar: float
    var_cost_dollar: float
    cvar_cost_dollar: float
    weighted_objective: float


class WeatherRiskFrontierPoint(BaseModel):
    risk_weight: float
    committed_precharge_kwh_th: float
    expected_cost_dollar: float
    cvar_cost_dollar: float
    var_cost_dollar: float


def _prep_wx(scenarios_df: pd.DataFrame) -> tuple[list[str], list[float], list[float]]:
    scens = scenarios_df[scenarios_df["prob"].astype(float) > 0.0].copy()
    scens["prob"] = scens["prob"].astype(float) / float(scens["prob"].astype(float).sum())
    if "scenario_id" in scens.columns:
        s_ids = scens["scenario_id"].astype(str).tolist()
    else:
        s_ids = [f"W{i+1}" for i in range(len(scens))]
    return s_ids, scens["prob"].tolist(), scens["thermal_demand_kwh"].astype(float).tolist()


def solve_stochastic_building_dispatch(
    scenarios_df: pd.DataFrame,
    base_cost_dollar_kwh_th: float = 0.06,
    peak_topup_cost_dollar_kwh_th: float = 0.28,
    discomfort_penalty_dollar_kwh_th: float = 2.50,
    max_precharge_kwh_th: float = 480.0,
    max_peak_topup_kwh_th: float = 220.0,
    solver_cfg: SolverConfig | None = None,
) -> StochasticWeatherResult:
    """Optimize off-peak thermal pre-charging across weather scenarios with VSS & EVPI."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    s_ids, prob, demand_th = _prep_wx(scenarios_df)
    w_ids = list(range(len(prob)))

    model = pyo.ConcreteModel()
    model.W = pyo.Set(initialize=w_ids)
    model.x = pyo.Var(bounds=(0.0, max_precharge_kwh_th))
    model.y = pyo.Var(model.W, bounds=(0.0, max_peak_topup_kwh_th))
    model.s = pyo.Var(model.W, domain=pyo.NonNegativeReals)

    model.obj = pyo.Objective(
        expr=base_cost_dollar_kwh_th * model.x
        + sum(
            prob[w]
            * (
                peak_topup_cost_dollar_kwh_th * model.y[w]
                + discomfort_penalty_dollar_kwh_th * model.s[w]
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
            expected_total_cost_dollar=0.0,
            eev_cost_dollar=0.0,
            wait_and_see_cost_dollar=0.0,
            expected_peak_topup_kwh_th=0.0,
            expected_discomfort_kwh_th=0.0,
            deterministic_avg_precharge_kwh_th=0.0,
            vss_savings_dollar=0.0,
            evpi_dollar=0.0,
            scenario_outcomes=[],
        )

    x_opt = float(pyo.value(model.x))
    rp_cost = float(pyo.value(model.obj))
    exp_topup = sum(prob[w] * float(pyo.value(model.y[w])) for w in w_ids)
    exp_disc = sum(prob[w] * float(pyo.value(model.s[w])) for w in w_ids)

    outcomes: list[WeatherScenarioOutcome] = []
    for w in w_ids:
        yw = float(pyo.value(model.y[w]))
        sw = float(pyo.value(model.s[w]))
        sc_cost = (
            base_cost_dollar_kwh_th * x_opt
            + peak_topup_cost_dollar_kwh_th * yw
            + discomfort_penalty_dollar_kwh_th * sw
        )
        outcomes.append(
            WeatherScenarioOutcome(
                scenario_id=s_ids[w],
                prob=round(prob[w], 4),
                thermal_demand_kwh=round(demand_th[w], 2),
                peak_topup_kwh_th=round(yw, 2),
                discomfort_kwh_th=round(sw, 2),
                scenario_cost_dollar=round(sc_cost, 2),
            )
        )

    mean_demand = sum(prob[w] * demand_th[w] for w in w_ids)
    x_det = min(max_precharge_kwh_th, mean_demand)
    eev_cost = base_cost_dollar_kwh_th * x_det
    for w in w_ids:
        rem = max(0.0, demand_th[w] - x_det)
        y_use = min(rem, max_peak_topup_kwh_th)
        s_use = max(0.0, rem - y_use)
        eev_cost += prob[w] * (
            peak_topup_cost_dollar_kwh_th * y_use + discomfort_penalty_dollar_kwh_th * s_use
        )

    ws_cost = 0.0
    for w in w_ids:
        d = demand_th[w]
        x_w = min(d, max_precharge_kwh_th)
        rem = max(0.0, d - x_w)
        y_w = min(rem, max_peak_topup_kwh_th)
        s_w = max(0.0, rem - y_w)
        ws_cost += prob[w] * (
            base_cost_dollar_kwh_th * x_w
            + peak_topup_cost_dollar_kwh_th * y_w
            + discomfort_penalty_dollar_kwh_th * s_w
        )

    return StochasticWeatherResult(
        status=meta.termination,
        committed_precharge_kwh_th=round(x_opt, 2),
        expected_total_cost_dollar=round(rp_cost, 2),
        eev_cost_dollar=round(eev_cost, 2),
        wait_and_see_cost_dollar=round(ws_cost, 2),
        expected_peak_topup_kwh_th=round(exp_topup, 2),
        expected_discomfort_kwh_th=round(exp_disc, 2),
        deterministic_avg_precharge_kwh_th=round(x_det, 2),
        vss_savings_dollar=round(max(0.0, eev_cost - rp_cost), 2),
        evpi_dollar=round(max(0.0, rp_cost - ws_cost), 2),
        scenario_outcomes=outcomes,
    )


def solve_cvar_building_dispatch(
    scenarios_df: pd.DataFrame,
    alpha: float = 0.80,
    risk_weight: float = 0.50,
    base_cost_dollar_kwh_th: float = 0.06,
    peak_topup_cost_dollar_kwh_th: float = 0.28,
    discomfort_penalty_dollar_kwh_th: float = 2.50,
    max_precharge_kwh_th: float = 480.0,
    max_peak_topup_kwh_th: float = 220.0,
    solver_cfg: SolverConfig | None = None,
) -> CVaRWeatherResult:
    """Solve mean-CVaR stochastic pre-charging protecting against extreme cold snaps."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    _, prob, demand_th = _prep_wx(scenarios_df)
    w_ids = list(range(len(prob)))

    model = pyo.ConcreteModel()
    model.W = pyo.Set(initialize=w_ids)
    model.x = pyo.Var(bounds=(0.0, max_precharge_kwh_th))
    model.y = pyo.Var(model.W, bounds=(0.0, max_peak_topup_kwh_th))
    model.s = pyo.Var(model.W, domain=pyo.NonNegativeReals)
    model.eta = pyo.Var(domain=pyo.Reals)
    model.xi = pyo.Var(model.W, domain=pyo.NonNegativeReals)

    def _sc_cost(m, w):
        return (
            base_cost_dollar_kwh_th * m.x
            + peak_topup_cost_dollar_kwh_th * m.y[w]
            + discomfort_penalty_dollar_kwh_th * m.s[w]
        )

    exp_expr = sum(prob[w] * _sc_cost(model, w) for w in model.W)
    cvar_expr = model.eta + (1.0 / (1.0 - alpha)) * sum(prob[w] * model.xi[w] for w in model.W)
    model.obj = pyo.Objective(
        expr=(1.0 - risk_weight) * exp_expr + risk_weight * cvar_expr, sense=pyo.minimize
    )
    model.balance = pyo.Constraint(
        model.W, rule=lambda m, w: m.x + m.y[w] + m.s[w] >= demand_th[w]
    )
    model.cvar_link = pyo.Constraint(
        model.W, rule=lambda m, w: m.xi[w] >= _sc_cost(m, w) - m.eta
    )

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return CVaRWeatherResult(
            status=meta.termination, alpha=alpha, risk_weight=risk_weight,
            committed_precharge_kwh_th=0.0, expected_cost_dollar=0.0,
            var_cost_dollar=0.0, cvar_cost_dollar=0.0, weighted_objective=0.0,
        )

    return CVaRWeatherResult(
        status=meta.termination,
        alpha=round(alpha, 2),
        risk_weight=round(risk_weight, 2),
        committed_precharge_kwh_th=round(float(pyo.value(model.x)), 2),
        expected_cost_dollar=round(float(pyo.value(exp_expr)), 2),
        var_cost_dollar=round(float(pyo.value(model.eta)), 2),
        cvar_cost_dollar=round(float(pyo.value(cvar_expr)), 2),
        weighted_objective=round(float(pyo.value(model.obj)), 2),
    )


def sweep_weather_risk_frontier(
    scenarios_df: pd.DataFrame,
    risk_weights: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0),
    alpha: float = 0.80,
    solver_cfg: SolverConfig | None = None,
) -> list[WeatherRiskFrontierPoint]:
    """Sweep risk weight to map expected cost vs. CVaR_80 weather tail risk."""
    pts: list[WeatherRiskFrontierPoint] = []
    for rw in risk_weights:
        r = solve_cvar_building_dispatch(
            scenarios_df, alpha=alpha, risk_weight=float(rw), solver_cfg=solver_cfg
        )
        pts.append(
            WeatherRiskFrontierPoint(
                risk_weight=round(float(rw), 2),
                committed_precharge_kwh_th=r.committed_precharge_kwh_th,
                expected_cost_dollar=r.expected_cost_dollar,
                cvar_cost_dollar=r.cvar_cost_dollar,
                var_cost_dollar=r.var_cost_dollar,
            )
        )
    return pts
