"""Recipe 4.11: Two-stage stochastic renewable dispatch & reserve sizing LP."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class StochasticDispatchResult(BaseModel):
    status: str
    base_dispatch_mw: dict[str, float]
    expected_total_cost_nzd_h: float
    expected_curtailment_mw: float
    expected_reserve_activation_mw: float
    vss_savings_nzd_h: float


def solve_stochastic_renewable_dispatch(
    generators_df: pd.DataFrame,
    scenarios_df: pd.DataFrame,
    load_mw: float,
    max_up_reserve_mw: float = 150.0,
    up_reserve_cost_nzd_mwh: float = 180.0,
    curtail_penalty_nzd_mwh: float = 25.0,
    voll_nzd_mwh: float = 5_000.0,
    solver_cfg: SolverConfig | None = None,
) -> StochasticDispatchResult:
    """Solve two-stage stochastic economic dispatch across probabilistic renewable scenarios."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    gens = generators_df["gen_id"].astype(str).tolist()
    g_map = {str(r.gen_id): r for r in generators_df.itertuples(index=False)}

    scens = scenarios_df[scenarios_df["prob"].astype(float) > 0.0].copy()
    scens["prob"] = scens["prob"].astype(float) / float(scens["prob"].astype(float).sum())
    w_ids = list(range(len(scens)))
    prob = scens["prob"].tolist()
    ren_mw = scens["renewable_mw"].astype(float).tolist()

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
        expr=sum(float(g_map[g].var_cost_nzd_mwh) * model.p[g] for g in model.G)
        + sum(
            prob[w]
            * (
                up_reserve_cost_nzd_mwh * model.r_up[w]
                + curtail_penalty_nzd_mwh * model.curt[w]
                + voll_nzd_mwh * model.shed[w]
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
            expected_total_cost_nzd_h=0.0,
            expected_curtailment_mw=0.0,
            expected_reserve_activation_mw=0.0,
            vss_savings_nzd_h=0.0,
        )

    base_disp = {g: round(float(pyo.value(model.p[g])), 2) for g in model.G}
    rp_cost = float(pyo.value(model.obj))
    exp_curt = sum(prob[w] * float(pyo.value(model.curt[w])) for w in model.W)
    exp_res = sum(prob[w] * float(pyo.value(model.r_up[w])) for w in model.W)

    mean_ren = sum(prob[w] * ren_mw[w] for w in w_ids)
    det_net_load = max(0.0, load_mw - mean_ren)
    det_m = pyo.ConcreteModel()
    det_m.G = pyo.Set(initialize=gens)
    det_m.p = pyo.Var(
        det_m.G, bounds=lambda _, g: (float(g_map[g].p_min_mw), float(g_map[g].p_max_mw))
    )
    det_m.obj = pyo.Objective(
        expr=sum(float(g_map[g].var_cost_nzd_mwh) * det_m.p[g] for g in det_m.G),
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
                eev_cost += prob[w] * (up_reserve_cost_nzd_mwh * r_use + voll_nzd_mwh * s_use)
            else:
                eev_cost += prob[w] * curtail_penalty_nzd_mwh * abs(imbalance)
        vss = max(0.0, eev_cost - rp_cost)
    else:
        vss = 0.0

    return StochasticDispatchResult(
        status=meta.termination,
        base_dispatch_mw=base_disp,
        expected_total_cost_nzd_h=round(rp_cost, 2),
        expected_curtailment_mw=round(exp_curt, 2),
        expected_reserve_activation_mw=round(exp_res, 2),
        vss_savings_nzd_h=round(vss, 2),
    )
