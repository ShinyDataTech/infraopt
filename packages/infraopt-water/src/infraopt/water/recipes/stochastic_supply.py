"""Recipe 3.11: Two-stage stochastic & CVaR risk-averse bulk water supply LP."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class StochasticSupplyResult(BaseModel):
    status: str
    committed_capacity_ml: dict[str, float]
    expected_total_cost_dollar: float
    expected_shortfall_ml: float
    vss_savings_dollar: float


class CVaRSupplyResult(BaseModel):
    status: str
    alpha: float
    risk_weight_lambda: float
    committed_capacity_ml: dict[str, float]
    total_committed_ml: float
    expected_total_cost_dollar: float
    var_eta_dollar: float
    cvar_tail_cost_dollar: float
    expected_shortfall_ml: float
    evpi_dollar: float
    vss_savings_dollar: float
    scenario_costs_dollar: dict[str, float]
    scenario_shortfalls_ml: dict[str, float]


def solve_stochastic_water_supply(
    sources_df: pd.DataFrame,
    scenarios_df: pd.DataFrame,
    shortfall_penalty_dollar_ml: float = 4_500.0,
    solver_cfg: SolverConfig | None = None,
) -> StochasticSupplyResult:
    """Allocate bulk water source commitments across dry, normal, and wet inflow scenarios."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    sources = sources_df["source_id"].astype(str).tolist()
    s_map = {str(r.source_id): r for r in sources_df.itertuples(index=False)}

    df = scenarios_df[scenarios_df["prob"].astype(float) > 0.0].copy()
    scens = sorted(df["scenario_id"].astype(str).unique().tolist())
    raw_probs = df.groupby("scenario_id")["prob"].first().to_dict()
    p_sum = sum(float(v) for v in raw_probs.values())
    prob = {str(k): float(v) / p_sum for k, v in raw_probs.items()}
    demand = {
        str(k): float(v) for k, v in df.groupby("scenario_id")["demand_ml"].first().to_dict().items()
    }
    avail = {
        (str(r.source_id), str(r.scenario_id)): float(r.avail_inflow_ml)
        for r in df.itertuples(index=False)
    }

    model = pyo.ConcreteModel()
    model.S = pyo.Set(initialize=sources)
    model.W = pyo.Set(initialize=scens)
    model.x = pyo.Var(
        model.S,
        domain=pyo.NonNegativeReals,
        bounds=lambda _, s: (0.0, float(s_map[s].max_capacity_ml)),
    )
    model.y = pyo.Var(model.S, model.W, domain=pyo.NonNegativeReals)
    model.u = pyo.Var(model.W, domain=pyo.NonNegativeReals)

    model.obj = pyo.Objective(
        expr=sum(float(s_map[s].reserve_cost_dollar_ml) * model.x[s] for s in model.S)
        + sum(
            prob[w]
            * (
                sum(float(s_map[s].var_cost_dollar_ml) * model.y[s, w] for s in model.S)
                + shortfall_penalty_dollar_ml * model.u[w]
            )
            for w in model.W
        ),
        sense=pyo.minimize,
    )
    model.dem_bal = pyo.Constraint(
        model.W, rule=lambda m, w: sum(m.y[s, w] for s in m.S) + m.u[w] >= demand[w]
    )
    model.cap_lim = pyo.Constraint(model.S, model.W, rule=lambda m, s, w: m.y[s, w] <= m.x[s])
    model.inflow_lim = pyo.Constraint(
        model.S, model.W, rule=lambda m, s, w: m.y[s, w] <= avail.get((s, w), 0.0)
    )

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return StochasticSupplyResult(
            status=meta.termination,
            committed_capacity_ml={},
            expected_total_cost_dollar=0.0,
            expected_shortfall_ml=0.0,
            vss_savings_dollar=0.0,
        )

    committed = {s: round(float(pyo.value(model.x[s])), 2) for s in model.S}
    rp_cost = float(pyo.value(model.obj))
    exp_shortfall = sum(prob[w] * float(pyo.value(model.u[w])) for w in model.W)

    mean_demand = sum(prob[w] * demand[w] for w in scens)
    det_avail = {s: sum(prob[w] * avail.get((s, w), 0.0) for w in scens) for s in sources}
    det_model = pyo.ConcreteModel()
    det_model.S = pyo.Set(initialize=sources)
    det_model.x = pyo.Var(
        det_model.S, bounds=lambda _, s: (0.0, min(float(s_map[s].max_capacity_ml), det_avail[s]))
    )
    det_model.u = pyo.Var(domain=pyo.NonNegativeReals)
    det_model.obj = pyo.Objective(
        expr=sum(
            (float(s_map[s].reserve_cost_dollar_ml) + float(s_map[s].var_cost_dollar_ml)) * det_model.x[s]
            for s in det_model.S
        )
        + shortfall_penalty_dollar_ml * det_model.u,
        sense=pyo.minimize,
    )
    det_model.dem = pyo.Constraint(
        expr=sum(det_model.x[s] for s in det_model.S) + det_model.u >= mean_demand
    )
    det_meta = solve_pyomo_model(det_model, cfg)
    if det_meta.termination.lower() == "optimal":
        x_det = {s: float(pyo.value(det_model.x[s])) for s in sources}
        eev_cost = sum(float(s_map[s].reserve_cost_dollar_ml) * x_det[s] for s in sources)
        for w in scens:
            rem_dem = demand[w]
            for s in sorted(sources, key=lambda sid: float(s_map[sid].var_cost_dollar_ml)):
                take = min(rem_dem, x_det[s], avail.get((s, w), 0.0))
                eev_cost += prob[w] * float(s_map[s].var_cost_dollar_ml) * take
                rem_dem -= take
            eev_cost += prob[w] * shortfall_penalty_dollar_ml * max(0.0, rem_dem)
        vss = max(0.0, eev_cost - rp_cost)
    else:
        vss = 0.0

    return StochasticSupplyResult(
        status=meta.termination,
        committed_capacity_ml=committed,
        expected_total_cost_dollar=round(rp_cost, 2),
        expected_shortfall_ml=round(exp_shortfall, 2),
        vss_savings_dollar=round(vss, 2),
    )


def solve_cvar_water_supply(
    sources_df: pd.DataFrame,
    scenarios_df: pd.DataFrame,
    shortfall_penalty_dollar_ml: float = 4_500.0,
    alpha: float = 0.80,
    risk_weight_lambda: float = 0.5,
    solver_cfg: SolverConfig | None = None,
) -> CVaRSupplyResult:
    """Rockafellar-Uryasev CVaR risk-averse bulk water supply LP with EVPI & VSS."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    sources = sources_df["source_id"].astype(str).tolist()
    s_map = {str(r.source_id): r for r in sources_df.itertuples(index=False)}

    df = scenarios_df[scenarios_df["prob"].astype(float) > 0.0].copy()
    scens = sorted(df["scenario_id"].astype(str).unique().tolist())
    raw_probs = df.groupby("scenario_id")["prob"].first().to_dict()
    p_sum = sum(float(v) for v in raw_probs.values())
    prob = {str(k): float(v) / p_sum for k, v in raw_probs.items()}
    demand = {
        str(k): float(v) for k, v in df.groupby("scenario_id")["demand_ml"].first().to_dict().items()
    }
    avail = {
        (str(r.source_id), str(r.scenario_id)): float(r.avail_inflow_ml)
        for r in df.itertuples(index=False)
    }

    model = pyo.ConcreteModel()
    model.S = pyo.Set(initialize=sources)
    model.W = pyo.Set(initialize=scens)
    model.x = pyo.Var(
        model.S,
        domain=pyo.NonNegativeReals,
        bounds=lambda _, s: (0.0, float(s_map[s].max_capacity_ml)),
    )
    model.y = pyo.Var(model.S, model.W, domain=pyo.NonNegativeReals)
    model.u = pyo.Var(model.W, domain=pyo.NonNegativeReals)
    model.eta = pyo.Var(domain=pyo.Reals)
    model.v_tail = pyo.Var(model.W, domain=pyo.NonNegativeReals)

    def scen_cost(m, w):
        return (
            sum(float(s_map[s].reserve_cost_dollar_ml) * m.x[s] for s in m.S)
            + sum(float(s_map[s].var_cost_dollar_ml) * m.y[s, w] for s in m.S)
            + shortfall_penalty_dollar_ml * m.u[w]
        )

    exp_expr = sum(prob[w] * scen_cost(model, w) for w in model.W)
    cvar_expr = model.eta + (1.0 / (1.0 - alpha)) * sum(prob[w] * model.v_tail[w] for w in model.W)
    # Tiny tie-breaker (1e-6) ensures tight eta even when lambda=0
    lam = float(risk_weight_lambda)
    model.obj = pyo.Objective(
        expr=(1.0 - lam) * exp_expr + max(lam, 1e-6) * cvar_expr,
        sense=pyo.minimize,
    )
    model.dem_bal = pyo.Constraint(
        model.W, rule=lambda m, w: sum(m.y[s, w] for s in m.S) + m.u[w] >= demand[w]
    )
    model.cap_lim = pyo.Constraint(model.S, model.W, rule=lambda m, s, w: m.y[s, w] <= m.x[s])
    model.inflow_lim = pyo.Constraint(
        model.S, model.W, rule=lambda m, s, w: m.y[s, w] <= avail.get((s, w), 0.0)
    )
    model.tail_link = pyo.Constraint(
        model.W, rule=lambda m, w: m.v_tail[w] >= scen_cost(m, w) - m.eta
    )

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return CVaRSupplyResult(
            status=meta.termination,
            alpha=alpha,
            risk_weight_lambda=lam,
            committed_capacity_ml={},
            total_committed_ml=0.0,
            expected_total_cost_dollar=0.0,
            var_eta_dollar=0.0,
            cvar_tail_cost_dollar=0.0,
            expected_shortfall_ml=0.0,
            evpi_dollar=0.0,
            vss_savings_dollar=0.0,
            scenario_costs_dollar={},
            scenario_shortfalls_ml={},
        )

    committed = {s: round(float(pyo.value(model.x[s])), 2) for s in model.S}
    exp_cost = float(pyo.value(exp_expr))
    cvar_cost = float(pyo.value(cvar_expr))
    eta_val = float(pyo.value(model.eta))
    exp_short = sum(prob[w] * float(pyo.value(model.u[w])) for w in model.W)
    scen_costs = {
        w: round(
            sum(float(s_map[s].reserve_cost_dollar_ml) * committed[s] for s in sources)
            + sum(float(s_map[s].var_cost_dollar_ml) * float(pyo.value(model.y[s, w])) for s in sources)
            + shortfall_penalty_dollar_ml * float(pyo.value(model.u[w])),
            2,
        )
        for w in scens
    }
    scen_shorts = {w: round(float(pyo.value(model.u[w])), 2) for w in scens}

    # Wait-and-see oracle cost (EVPI)
    ws_cost = 0.0
    for w in scens:
        rem = demand[w]
        for s in sorted(
            sources,
            key=lambda sid: float(s_map[sid].reserve_cost_dollar_ml) + float(s_map[sid].var_cost_dollar_ml),
        ):
            take = min(rem, float(s_map[s].max_capacity_ml), avail.get((s, w), 0.0))
            ws_cost += prob[w] * (
                float(s_map[s].reserve_cost_dollar_ml) + float(s_map[s].var_cost_dollar_ml)
            ) * take
            rem -= take
        ws_cost += prob[w] * shortfall_penalty_dollar_ml * max(0.0, rem)

    rn = solve_stochastic_water_supply(
        sources_df, scenarios_df, shortfall_penalty_dollar_ml=shortfall_penalty_dollar_ml, solver_cfg=cfg
    )
    evpi = max(0.0, rn.expected_total_cost_dollar - ws_cost)

    return CVaRSupplyResult(
        status=meta.termination,
        alpha=alpha,
        risk_weight_lambda=lam,
        committed_capacity_ml=committed,
        total_committed_ml=round(sum(committed.values()), 2),
        expected_total_cost_dollar=round(exp_cost, 2),
        var_eta_dollar=round(eta_val, 2),
        cvar_tail_cost_dollar=round(cvar_cost, 2),
        expected_shortfall_ml=round(exp_short, 2),
        evpi_dollar=round(evpi, 2),
        vss_savings_dollar=rn.vss_savings_dollar,
        scenario_costs_dollar=scen_costs,
        scenario_shortfalls_ml=scen_shorts,
    )


def sweep_supply_risk_frontier(
    sources_df: pd.DataFrame,
    scenarios_df: pd.DataFrame,
    lambdas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    alpha: float = 0.80,
    shortfall_penalty_dollar_ml: float = 4_500.0,
    solver_cfg: SolverConfig | None = None,
) -> list[CVaRSupplyResult]:
    """Sweep risk-aversion weight lambda in [0, 1] to trace expected-cost vs. drought CVaR."""
    return [
        solve_cvar_water_supply(
            sources_df,
            scenarios_df,
            shortfall_penalty_dollar_ml=shortfall_penalty_dollar_ml,
            alpha=alpha,
            risk_weight_lambda=float(lam),
            solver_cfg=solver_cfg,
        )
        for lam in lambdas
    ]
