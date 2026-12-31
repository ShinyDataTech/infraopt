"""Recipe 11.1: Two-stage stochastic capacity sizing LP with VSS calculation."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class StochasticSizingResult(BaseModel):
    status: str
    optimal_capacity: float
    expected_total_cost: float
    expected_capex: float
    expected_shortfall_cost: float
    deterministic_avg_capacity: float
    vss_savings: float


def solve_stochastic_capacity(
    scenarios_df: pd.DataFrame,
    capex_per_unit: float = 120.0,
    shortfall_penalty_per_unit: float = 450.0,
    max_capacity: float = 500.0,
    solver_cfg: SolverConfig | None = None,
) -> StochasticSizingResult:
    """Solve two-stage stochastic capacity sizing and report Value of the Stochastic Solution."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    scens = scenarios_df.copy()
    scens["prob"] = scens["prob"].astype(float) / float(scens["prob"].astype(float).sum())

    model = pyo.ConcreteModel()
    model.W = pyo.RangeSet(0, len(scens) - 1)

    demand = scens["demand"].astype(float).tolist()
    prob = scens["prob"].astype(float).tolist()

    model.x = pyo.Var(bounds=(0.0, float(max_capacity)))
    model.y = pyo.Var(model.W, domain=pyo.NonNegativeReals)
    model.s = pyo.Var(model.W, domain=pyo.NonNegativeReals)

    model.obj = pyo.Objective(
        expr=capex_per_unit * model.x
        + sum(prob[w] * shortfall_penalty_per_unit * model.y[w] for w in model.W),
        sense=pyo.minimize,
    )
    model.balance = pyo.Constraint(
        model.W, rule=lambda m, w: m.x + m.y[w] - m.s[w] == demand[w]
    )

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return StochasticSizingResult(
            status=meta.termination,
            optimal_capacity=0.0,
            expected_total_cost=0.0,
            expected_capex=0.0,
            expected_shortfall_cost=0.0,
            deterministic_avg_capacity=0.0,
            vss_savings=0.0,
        )

    x_opt = float(pyo.value(model.x))
    exp_capex = capex_per_unit * x_opt
    exp_shortfall = sum(
        prob[w] * shortfall_penalty_per_unit * float(pyo.value(model.y[w]))
        for w in model.W
    )
    exp_total = exp_capex + exp_shortfall

    mean_demand = float(sum(p * d for p, d in zip(prob, demand, strict=True)))
    x_det = min(float(max_capacity), mean_demand)
    det_exp_cost = capex_per_unit * x_det + sum(
        prob[w] * shortfall_penalty_per_unit * max(0.0, demand[w] - x_det)
        for w in range(len(demand))
    )
    vss = max(0.0, det_exp_cost - exp_total)

    return StochasticSizingResult(
        status=meta.termination,
        optimal_capacity=round(x_opt, 2),
        expected_total_cost=round(exp_total, 2),
        expected_capex=round(exp_capex, 2),
        expected_shortfall_cost=round(exp_shortfall, 2),
        deterministic_avg_capacity=round(x_det, 2),
        vss_savings=round(vss, 2),
    )


class CVaRSizingResult(BaseModel):
    status: str
    optimal_capacity: float
    expected_total_cost: float
    cvar_cost: float
    var_threshold: float
    wait_and_see_cost: float
    evpi: float
    vss_savings: float
    robust_worst_case_capacity: float
    robust_worst_case_cost: float
    scenario_costs: list[float]


def solve_cvar_stochastic_capacity(
    scenarios_df: pd.DataFrame,
    capex_per_unit: float = 120.0,
    shortfall_penalty_per_unit: float = 450.0,
    alpha: float = 0.90,
    risk_weight: float = 0.5,
    max_capacity: float = 600.0,
    solver_cfg: SolverConfig | None = None,
) -> CVaRSizingResult:
    """Two-stage stochastic sizing with Rockafellar-Uryasev CVaR tail risk, EVPI, VSS, and robust bound."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    scens = scenarios_df.copy()
    demand_col = "demand_ml" if "demand_ml" in scens.columns else "demand"
    demands = scens[demand_col].astype(float).tolist()
    probs = scens["prob"].astype(float)
    probs = (probs / float(probs.sum())).tolist()
    n_w = len(demands)

    m = pyo.ConcreteModel()
    m.W = pyo.RangeSet(0, n_w - 1)
    m.x = pyo.Var(bounds=(0.0, float(max_capacity)))
    m.y = pyo.Var(m.W, domain=pyo.NonNegativeReals)
    m.eta = pyo.Var()
    m.z = pyo.Var(m.W, domain=pyo.NonNegativeReals)

    m.bal = pyo.Constraint(m.W, rule=lambda mdl, w: mdl.x + mdl.y[w] >= demands[w])
    m.cvar_def = pyo.Constraint(
        m.W,
        rule=lambda mdl, w: mdl.z[w]
        >= capex_per_unit * mdl.x + shortfall_penalty_per_unit * mdl.y[w] - mdl.eta,
    )

    exp_cost_expr = capex_per_unit * m.x + sum(
        probs[w] * shortfall_penalty_per_unit * m.y[w] for w in m.W
    )
    cvar_expr = m.eta + (1.0 / (1.0 - float(alpha))) * sum(probs[w] * m.z[w] for w in m.W)
    lam = float(risk_weight)
    m.obj = pyo.Objective(expr=(1.0 - lam) * exp_cost_expr + lam * cvar_expr, sense=pyo.minimize)

    meta = solve_pyomo_model(m, cfg)
    if meta.termination.lower() != "optimal":
        return CVaRSizingResult(
            status=meta.termination,
            optimal_capacity=0.0,
            expected_total_cost=0.0,
            cvar_cost=0.0,
            var_threshold=0.0,
            wait_and_see_cost=0.0,
            evpi=0.0,
            vss_savings=0.0,
            robust_worst_case_capacity=0.0,
            robust_worst_case_cost=0.0,
            scenario_costs=[],
        )

    x_opt = float(pyo.value(m.x))
    exp_tot = float(pyo.value(exp_cost_expr))
    cvar_val = float(pyo.value(cvar_expr))
    var_val = float(pyo.value(m.eta))
    scen_costs = [
        round(capex_per_unit * x_opt + shortfall_penalty_per_unit * max(0.0, d - x_opt), 2)
        for d in demands
    ]

    # Risk-neutral stochastic benchmark for exact EVPI and VSS
    rn_res = solve_stochastic_capacity(
        scens.rename(columns={demand_col: "demand"}),
        capex_per_unit=capex_per_unit,
        shortfall_penalty_per_unit=shortfall_penalty_per_unit,
        max_capacity=max_capacity,
        solver_cfg=cfg,
    )
    ws_cost = sum(probs[w] * (capex_per_unit * min(max_capacity, demands[w]) + shortfall_penalty_per_unit * max(0.0, demands[w] - max_capacity)) for w in range(n_w))
    evpi = max(0.0, rn_res.expected_total_cost - ws_cost)

    worst_d = max(demands)
    robust_x = min(float(max_capacity), worst_d)
    robust_cost = capex_per_unit * robust_x + shortfall_penalty_per_unit * max(0.0, worst_d - robust_x)

    return CVaRSizingResult(
        status=meta.termination,
        optimal_capacity=round(x_opt, 2),
        expected_total_cost=round(exp_tot, 2),
        cvar_cost=round(cvar_val, 2),
        var_threshold=round(var_val, 2),
        wait_and_see_cost=round(ws_cost, 2),
        evpi=round(evpi, 2),
        vss_savings=rn_res.vss_savings,
        robust_worst_case_capacity=round(robust_x, 2),
        robust_worst_case_cost=round(robust_cost, 2),
        scenario_costs=scen_costs,
    )
