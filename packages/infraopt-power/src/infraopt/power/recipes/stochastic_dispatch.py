"""Recipes 4.11 & 4.11b: Stochastic renewable dispatch, VSS/EVPI, and CVaR risk frontier."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class ScenarioDispatchOutcome(BaseModel):
    scenario_id: str
    prob: float
    renewable_mw: float
    reserve_up_mw: float
    curtailment_mw: float
    load_shed_mw: float
    scenario_cost_dollar_h: float


class StochasticDispatchResult(BaseModel):
    status: str
    base_dispatch_mw: dict[str, float]
    expected_total_cost_dollar_h: float
    eev_cost_dollar_h: float
    wait_and_see_cost_dollar_h: float
    vss_savings_dollar_h: float
    evpi_dollar_h: float
    expected_curtailment_mw: float
    expected_reserve_activation_mw: float
    scenario_outcomes: list[ScenarioDispatchOutcome]


class CVaRDispatchResult(BaseModel):
    status: str
    alpha: float
    risk_weight: float
    base_dispatch_mw: dict[str, float]
    expected_cost_dollar_h: float
    var_cost_dollar_h: float
    cvar_cost_dollar_h: float
    weighted_objective: float


class DispatchRiskFrontierPoint(BaseModel):
    risk_weight: float
    expected_cost_dollar_h: float
    cvar_cost_dollar_h: float
    var_cost_dollar_h: float
    total_base_mw: float


def _prep_scenarios(scenarios_df: pd.DataFrame) -> tuple[list[str], list[float], list[float]]:
    scens = scenarios_df[scenarios_df["prob"].astype(float) > 0.0].copy()
    scens["prob"] = scens["prob"].astype(float) / float(scens["prob"].astype(float).sum())
    if "scenario_id" in scens.columns:
        s_ids = scens["scenario_id"].astype(str).tolist()
    else:
        s_ids = [f"S{i+1}" for i in range(len(scens))]
    return s_ids, scens["prob"].tolist(), scens["renewable_mw"].astype(float).tolist()


def solve_stochastic_renewable_dispatch(
    generators_df: pd.DataFrame,
    scenarios_df: pd.DataFrame,
    load_mw: float,
    max_up_reserve_mw: float = 150.0,
    up_reserve_cost_dollar_mwh: float = 180.0,
    curtail_penalty_dollar_mwh: float = 25.0,
    voll_dollar_mwh: float = 5_000.0,
    solver_cfg: SolverConfig | None = None,
) -> StochasticDispatchResult:
    """Solve two-stage stochastic economic dispatch with EEV, WS, VSS, and EVPI."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    gens = generators_df["gen_id"].astype(str).tolist()
    g_map = {str(r.gen_id): r for r in generators_df.itertuples(index=False)}
    s_ids, prob, ren_mw = _prep_scenarios(scenarios_df)
    w_ids = list(range(len(prob)))

    model = pyo.ConcreteModel()
    model.G = pyo.Set(initialize=gens)
    model.W = pyo.Set(initialize=w_ids)
    model.p = pyo.Var(
        model.G, bounds=lambda _, g: (float(g_map[g].p_min_mw), float(g_map[g].p_max_mw))
    )
    model.r_up = pyo.Var(model.W, bounds=(0.0, max_up_reserve_mw))
    model.curt = pyo.Var(model.W, bounds=lambda _, w: (0.0, ren_mw[w]))
    model.shed = pyo.Var(model.W, domain=pyo.NonNegativeReals)

    model.obj = pyo.Objective(
        expr=sum(float(g_map[g].var_cost_dollar_mwh) * model.p[g] for g in model.G)
        + sum(
            prob[w]
            * (
                up_reserve_cost_dollar_mwh * model.r_up[w]
                + curtail_penalty_dollar_mwh * model.curt[w]
                + voll_dollar_mwh * model.shed[w]
            )
            for w in model.W
        ),
        sense=pyo.minimize,
    )
    model.balance = pyo.Constraint(
        model.W,
        rule=lambda m, w: sum(m.p[g] for g in m.G)
        + (ren_mw[w] - m.curt[w])
        + m.r_up[w]
        + m.shed[w]
        == load_mw,
    )

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return StochasticDispatchResult(
            status=meta.termination,
            base_dispatch_mw={},
            expected_total_cost_dollar_h=0.0,
            eev_cost_dollar_h=0.0,
            wait_and_see_cost_dollar_h=0.0,
            vss_savings_dollar_h=0.0,
            evpi_dollar_h=0.0,
            expected_curtailment_mw=0.0,
            expected_reserve_activation_mw=0.0,
            scenario_outcomes=[],
        )

    base_disp = {g: round(float(pyo.value(model.p[g])), 2) for g in model.G}
    first_stage_cost = sum(float(g_map[g].var_cost_dollar_mwh) * float(pyo.value(model.p[g])) for g in gens)
    rp_cost = float(pyo.value(model.obj))
    exp_curt = sum(prob[w] * float(pyo.value(model.curt[w])) for w in w_ids)
    exp_res = sum(prob[w] * float(pyo.value(model.r_up[w])) for w in w_ids)

    outcomes: list[ScenarioDispatchOutcome] = []
    for w in w_ids:
        ru = float(pyo.value(model.r_up[w]))
        cu = float(pyo.value(model.curt[w]))
        sh = float(pyo.value(model.shed[w]))
        sc_cost = first_stage_cost + up_reserve_cost_dollar_mwh * ru + curtail_penalty_dollar_mwh * cu + voll_dollar_mwh * sh
        outcomes.append(
            ScenarioDispatchOutcome(
                scenario_id=s_ids[w],
                prob=round(prob[w], 4),
                renewable_mw=round(ren_mw[w], 2),
                reserve_up_mw=round(ru, 2),
                curtailment_mw=round(cu, 2),
                load_shed_mw=round(sh, 2),
                scenario_cost_dollar_h=round(sc_cost, 2),
            )
        )

    # EEV: solve expected-value deterministic problem, evaluate across all scenarios
    mean_ren = sum(prob[w] * ren_mw[w] for w in w_ids)
    det_net_load = max(0.0, load_mw - mean_ren)
    det_m = pyo.ConcreteModel()
    det_m.G = pyo.Set(initialize=gens)
    det_m.p = pyo.Var(
        det_m.G, bounds=lambda _, g: (float(g_map[g].p_min_mw), float(g_map[g].p_max_mw))
    )
    det_m.obj = pyo.Objective(
        expr=sum(float(g_map[g].var_cost_dollar_mwh) * det_m.p[g] for g in det_m.G),
        sense=pyo.minimize,
    )
    det_m.bal = pyo.Constraint(expr=sum(det_m.p[g] for g in det_m.G) == det_net_load)
    det_meta = solve_pyomo_model(det_m, cfg)
    if det_meta.termination.lower() == "optimal":
        p_det_sum = sum(float(pyo.value(det_m.p[g])) for g in gens)
        eev_cost = float(pyo.value(det_m.obj))
        for w in w_ids:
            imbalance = load_mw - (p_det_sum + ren_mw[w])
            if imbalance > 0:
                r_use = min(imbalance, max_up_reserve_mw)
                s_use = max(0.0, imbalance - r_use)
                eev_cost += prob[w] * (up_reserve_cost_dollar_mwh * r_use + voll_dollar_mwh * s_use)
            else:
                eev_cost += prob[w] * curtail_penalty_dollar_mwh * abs(imbalance)
    else:
        eev_cost = rp_cost
    vss = max(0.0, eev_cost - rp_cost)

    # Wait-and-See (WS): solve perfect-foresight dispatch separately for each scenario
    ws_cost = 0.0
    for w in w_ids:
        wm = pyo.ConcreteModel()
        wm.G = pyo.Set(initialize=gens)
        wm.p = pyo.Var(wm.G, bounds=lambda _, g: (float(g_map[g].p_min_mw), float(g_map[g].p_max_mw)))
        wm.r_up = pyo.Var(bounds=(0.0, max_up_reserve_mw))
        wm.curt = pyo.Var(bounds=(0.0, ren_mw[w]))
        wm.shed = pyo.Var(domain=pyo.NonNegativeReals)
        wm.obj = pyo.Objective(
            expr=sum(float(g_map[g].var_cost_dollar_mwh) * wm.p[g] for g in wm.G)
            + up_reserve_cost_dollar_mwh * wm.r_up
            + curtail_penalty_dollar_mwh * wm.curt
            + voll_dollar_mwh * wm.shed,
            sense=pyo.minimize,
        )
        wm.bal = pyo.Constraint(
            expr=sum(wm.p[g] for g in wm.G) + (ren_mw[w] - wm.curt) + wm.r_up + wm.shed == load_mw
        )
        wmeta = solve_pyomo_model(wm, cfg)
        if wmeta.termination.lower() == "optimal":
            ws_cost += prob[w] * float(pyo.value(wm.obj))
    evpi = max(0.0, rp_cost - ws_cost)

    return StochasticDispatchResult(
        status=meta.termination,
        base_dispatch_mw=base_disp,
        expected_total_cost_dollar_h=round(rp_cost, 2),
        eev_cost_dollar_h=round(eev_cost, 2),
        wait_and_see_cost_dollar_h=round(ws_cost, 2),
        vss_savings_dollar_h=round(vss, 2),
        evpi_dollar_h=round(evpi, 2),
        expected_curtailment_mw=round(exp_curt, 2),
        expected_reserve_activation_mw=round(exp_res, 2),
        scenario_outcomes=outcomes,
    )


def solve_cvar_stochastic_dispatch(
    generators_df: pd.DataFrame,
    scenarios_df: pd.DataFrame,
    load_mw: float,
    alpha: float = 0.80,
    risk_weight: float = 0.5,
    max_up_reserve_mw: float = 150.0,
    up_reserve_cost_dollar_mwh: float = 180.0,
    curtail_penalty_dollar_mwh: float = 25.0,
    voll_dollar_mwh: float = 5_000.0,
    solver_cfg: SolverConfig | None = None,
) -> CVaRDispatchResult:
    """Solve mean-CVaR two-stage stochastic dispatch balancing expected vs. tail cost."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    gens = generators_df["gen_id"].astype(str).tolist()
    g_map = {str(r.gen_id): r for r in generators_df.itertuples(index=False)}
    _, prob, ren_mw = _prep_scenarios(scenarios_df)
    w_ids = list(range(len(prob)))

    model = pyo.ConcreteModel()
    model.G = pyo.Set(initialize=gens)
    model.W = pyo.Set(initialize=w_ids)
    model.p = pyo.Var(
        model.G, bounds=lambda _, g: (float(g_map[g].p_min_mw), float(g_map[g].p_max_mw))
    )
    model.r_up = pyo.Var(model.W, bounds=(0.0, max_up_reserve_mw))
    model.curt = pyo.Var(model.W, bounds=lambda _, w: (0.0, ren_mw[w]))
    model.shed = pyo.Var(model.W, domain=pyo.NonNegativeReals)
    model.eta = pyo.Var(domain=pyo.Reals)
    model.xi = pyo.Var(model.W, domain=pyo.NonNegativeReals)

    def _scen_cost(m, w):
        return (
            sum(float(g_map[g].var_cost_dollar_mwh) * m.p[g] for g in m.G)
            + up_reserve_cost_dollar_mwh * m.r_up[w]
            + curtail_penalty_dollar_mwh * m.curt[w]
            + voll_dollar_mwh * m.shed[w]
        )

    exp_cost_expr = sum(prob[w] * _scen_cost(model, w) for w in model.W)
    cvar_expr = model.eta + (1.0 / (1.0 - alpha)) * sum(prob[w] * model.xi[w] for w in model.W)
    model.obj = pyo.Objective(
        expr=(1.0 - risk_weight) * exp_cost_expr + risk_weight * cvar_expr,
        sense=pyo.minimize,
    )
    model.balance = pyo.Constraint(
        model.W,
        rule=lambda m, w: sum(m.p[g] for g in m.G)
        + (ren_mw[w] - m.curt[w])
        + m.r_up[w]
        + m.shed[w]
        == load_mw,
    )
    model.cvar_link = pyo.Constraint(
        model.W, rule=lambda m, w: m.xi[w] >= _scen_cost(m, w) - m.eta
    )

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return CVaRDispatchResult(
            status=meta.termination,
            alpha=alpha,
            risk_weight=risk_weight,
            base_dispatch_mw={},
            expected_cost_dollar_h=0.0,
            var_cost_dollar_h=0.0,
            cvar_cost_dollar_h=0.0,
            weighted_objective=0.0,
        )

    return CVaRDispatchResult(
        status=meta.termination,
        alpha=round(alpha, 2),
        risk_weight=round(risk_weight, 2),
        base_dispatch_mw={g: round(float(pyo.value(model.p[g])), 2) for g in model.G},
        expected_cost_dollar_h=round(float(pyo.value(exp_cost_expr)), 2),
        var_cost_dollar_h=round(float(pyo.value(model.eta)), 2),
        cvar_cost_dollar_h=round(float(pyo.value(cvar_expr)), 2),
        weighted_objective=round(float(pyo.value(model.obj)), 2),
    )


def sweep_dispatch_risk_frontier(
    generators_df: pd.DataFrame,
    scenarios_df: pd.DataFrame,
    load_mw: float,
    risk_weights: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    alpha: float = 0.80,
    solver_cfg: SolverConfig | None = None,
    **kwargs,
) -> list[DispatchRiskFrontierPoint]:
    """Sweep risk aversion weight to construct the expected-cost vs. CVaR frontier."""
    pts: list[DispatchRiskFrontierPoint] = []
    for rw in risk_weights:
        r = solve_cvar_stochastic_dispatch(
            generators_df, scenarios_df, load_mw, alpha=alpha, risk_weight=float(rw),
            solver_cfg=solver_cfg, **kwargs,
        )
        pts.append(
            DispatchRiskFrontierPoint(
                risk_weight=round(float(rw), 2),
                expected_cost_dollar_h=r.expected_cost_dollar_h,
                cvar_cost_dollar_h=r.cvar_cost_dollar_h,
                var_cost_dollar_h=r.var_cost_dollar_h,
                total_base_mw=round(sum(r.base_dispatch_mw.values()), 2),
            )
        )
    return pts
