"""Recipe 2.11: Two-stage stochastic & CVaR risk-averse DRT fleet sizing LP."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class StochasticDRTResult(BaseModel):
    status: str
    zone_fleet: dict[str, float]
    total_fleet_committed: float
    expected_total_cost_dollar: float
    expected_surge_cost_dollar: float
    vss_savings_dollar: float


class CVaRDRTResult(BaseModel):
    status: str
    alpha: float
    risk_weight_lambda: float
    zone_fleet: dict[str, float]
    total_fleet_committed: float
    expected_total_cost_dollar: float
    cvar_tail_cost_dollar: float
    var_eta_dollar: float
    evpi_dollar: float
    vss_savings_dollar: float
    scenario_costs_dollar: dict[str, float]


def solve_stochastic_drt_fleet(
    scenarios_df: pd.DataFrame,
    trips_per_veh_h: float = 4.0,
    base_veh_cost_dollar: float = 85.0,
    surge_penalty_per_trip_dollar: float = 32.0,
    max_total_fleet: float = 40.0,
    solver_cfg: SolverConfig | None = None,
) -> StochasticDRTResult:
    """Size a zonal DRT fleet across probabilistic ML demand scenarios."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    df = scenarios_df[scenarios_df["prob"].astype(float) > 0.0].copy()

    zones = sorted(df["zone_id"].astype(str).unique().tolist())
    scens = sorted(df["scenario_id"].astype(str).unique().tolist())

    scen_probs = df.groupby("scenario_id")["prob"].first().to_dict()
    prob_sum = sum(float(v) for v in scen_probs.values())
    prob = {str(k): float(v) / prob_sum for k, v in scen_probs.items()}
    demand = {
        (str(r.zone_id), str(r.scenario_id)): float(r.demand_trips_h)
        for r in df.itertuples(index=False)
    }

    model = pyo.ConcreteModel()
    model.Z = pyo.Set(initialize=zones)
    model.W = pyo.Set(initialize=scens)
    model.x = pyo.Var(model.Z, domain=pyo.NonNegativeReals)
    model.y = pyo.Var(model.Z, model.W, domain=pyo.NonNegativeReals)

    model.obj = pyo.Objective(
        expr=sum(base_veh_cost_dollar * model.x[z] for z in model.Z)
        + sum(
            prob[w] * surge_penalty_per_trip_dollar * model.y[z, w]
            for z in model.Z
            for w in model.W
        ),
        sense=pyo.minimize,
    )
    model.cover = pyo.Constraint(
        model.Z,
        model.W,
        rule=lambda m, z, w: trips_per_veh_h * m.x[z] + m.y[z, w] >= demand.get((z, w), 0.0),
    )
    model.fleet_cap = pyo.Constraint(expr=sum(model.x[z] for z in model.Z) <= max_total_fleet)

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return StochasticDRTResult(
            status=meta.termination,
            zone_fleet={},
            total_fleet_committed=0.0,
            expected_total_cost_dollar=0.0,
            expected_surge_cost_dollar=0.0,
            vss_savings_dollar=0.0,
        )

    zone_fleet = {z: round(float(pyo.value(model.x[z])), 2) for z in model.Z}
    tot_fleet = sum(zone_fleet.values())
    exp_surge = sum(
        prob[w] * surge_penalty_per_trip_dollar * float(pyo.value(model.y[z, w]))
        for z in model.Z
        for w in model.W
    )
    exp_total = base_veh_cost_dollar * tot_fleet + exp_surge

    det_x = {
        z: sum(prob[w] * demand.get((z, w), 0.0) for w in scens) / trips_per_veh_h for z in zones
    }
    det_total = sum(det_x.values())
    if det_total > max_total_fleet and det_total > 0:
        scale = max_total_fleet / det_total
        det_x = {z: v * scale for z, v in det_x.items()}

    det_exp_cost = base_veh_cost_dollar * sum(det_x.values()) + sum(
        prob[w]
        * surge_penalty_per_trip_dollar
        * max(0.0, demand.get((z, w), 0.0) - trips_per_veh_h * det_x[z])
        for z in zones
        for w in scens
    )
    vss = max(0.0, det_exp_cost - exp_total)

    return StochasticDRTResult(
        status=meta.termination,
        zone_fleet=zone_fleet,
        total_fleet_committed=round(tot_fleet, 2),
        expected_total_cost_dollar=round(exp_total, 2),
        expected_surge_cost_dollar=round(exp_surge, 2),
        vss_savings_dollar=round(vss, 2),
    )


def solve_cvar_drt_fleet(
    scenarios_df: pd.DataFrame,
    trips_per_veh_h: float = 4.0,
    base_veh_cost_dollar: float = 85.0,
    surge_penalty_per_trip_dollar: float = 32.0,
    max_total_fleet: float = 45.0,
    alpha: float = 0.80,
    risk_weight_lambda: float = 0.5,
    solver_cfg: SolverConfig | None = None,
) -> CVaRDRTResult:
    """Rockafellar-Uryasev CVaR risk-averse DRT fleet sizing with EVPI & VSS."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    df = scenarios_df[scenarios_df["prob"].astype(float) > 0.0].copy()

    zones = sorted(df["zone_id"].astype(str).unique().tolist())
    scens = sorted(df["scenario_id"].astype(str).unique().tolist())
    scen_probs = df.groupby("scenario_id")["prob"].first().to_dict()
    prob_sum = sum(float(v) for v in scen_probs.values())
    prob = {str(k): float(v) / prob_sum for k, v in scen_probs.items()}
    demand = {
        (str(r.zone_id), str(r.scenario_id)): float(r.demand_trips_h)
        for r in df.itertuples(index=False)
    }

    model = pyo.ConcreteModel()
    model.Z = pyo.Set(initialize=zones)
    model.W = pyo.Set(initialize=scens)
    model.x = pyo.Var(model.Z, domain=pyo.NonNegativeReals)
    model.y = pyo.Var(model.Z, model.W, domain=pyo.NonNegativeReals)
    model.eta = pyo.Var(domain=pyo.Reals)
    model.u = pyo.Var(model.W, domain=pyo.NonNegativeReals)

    def scen_cost(m, w):
        return sum(base_veh_cost_dollar * m.x[z] for z in m.Z) + sum(
            surge_penalty_per_trip_dollar * m.y[z, w] for z in m.Z
        )

    exp_cost_expr = sum(prob[w] * scen_cost(model, w) for w in model.W)
    cvar_expr = model.eta + (1.0 / (1.0 - alpha)) * sum(prob[w] * model.u[w] for w in model.W)

    model.obj = pyo.Objective(
        expr=(1.0 - risk_weight_lambda) * exp_cost_expr + risk_weight_lambda * cvar_expr,
        sense=pyo.minimize,
    )
    model.cover = pyo.Constraint(
        model.Z,
        model.W,
        rule=lambda m, z, w: trips_per_veh_h * m.x[z] + m.y[z, w] >= demand.get((z, w), 0.0),
    )
    model.tail = pyo.Constraint(model.W, rule=lambda m, w: m.u[w] >= scen_cost(m, w) - m.eta)
    model.fleet_cap = pyo.Constraint(expr=sum(model.x[z] for z in model.Z) <= max_total_fleet)

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return CVaRDRTResult(
            status=meta.termination,
            alpha=alpha,
            risk_weight_lambda=risk_weight_lambda,
            zone_fleet={},
            total_fleet_committed=0.0,
            expected_total_cost_dollar=0.0,
            cvar_tail_cost_dollar=0.0,
            var_eta_dollar=0.0,
            evpi_dollar=0.0,
            vss_savings_dollar=0.0,
            scenario_costs_dollar={},
        )

    zone_fleet = {z: round(float(pyo.value(model.x[z])), 2) for z in model.Z}
    tot_fleet = sum(zone_fleet.values())
    scen_costs = {
        w: round(
            base_veh_cost_dollar * tot_fleet
            + sum(
                surge_penalty_per_trip_dollar * float(pyo.value(model.y[z, w])) for z in zones
            ),
            2,
        )
        for w in scens
    }
    exp_cost = float(pyo.value(exp_cost_expr))
    cvar_val = float(pyo.value(cvar_expr))
    eta_val = float(pyo.value(model.eta))

    # Wait-and-see perfect information cost (EVPI)
    ws_cost = 0.0
    for w in scens:
        req = {z: demand.get((z, w), 0.0) / trips_per_veh_h for z in zones}
        req_sum = sum(req.values())
        if req_sum <= max_total_fleet:
            ws_cost += prob[w] * base_veh_cost_dollar * req_sum
        else:
            scale = max_total_fleet / req_sum
            used = {z: v * scale for z, v in req.items()}
            surge = sum(
                surge_penalty_per_trip_dollar
                * max(0.0, demand.get((z, w), 0.0) - trips_per_veh_h * used[z])
                for z in zones
            )
            ws_cost += prob[w] * (base_veh_cost_dollar * max_total_fleet + surge)
    rn_res = solve_stochastic_drt_fleet(
        scenarios_df, trips_per_veh_h, base_veh_cost_dollar,
        surge_penalty_per_trip_dollar, max_total_fleet, solver_cfg=cfg,
    )
    evpi = max(0.0, rn_res.expected_total_cost_dollar - ws_cost)

    return CVaRDRTResult(
        status=meta.termination,
        alpha=alpha,
        risk_weight_lambda=risk_weight_lambda,
        zone_fleet=zone_fleet,
        total_fleet_committed=round(tot_fleet, 2),
        expected_total_cost_dollar=round(exp_cost, 2),
        cvar_tail_cost_dollar=round(cvar_val, 2),
        var_eta_dollar=round(eta_val, 2),
        evpi_dollar=round(evpi, 2),
        vss_savings_dollar=rn_res.vss_savings_dollar,
        scenario_costs_dollar=scen_costs,
    )


def sweep_drt_risk_frontier(
    scenarios_df: pd.DataFrame,
    lambdas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    alpha: float = 0.80,
    max_total_fleet: float = 45.0,
    solver_cfg: SolverConfig | None = None,
) -> list[CVaRDRTResult]:
    """Sweep risk-aversion weight lambda in [0, 1] to trace Expected-Cost vs. CVaR frontier."""
    return [
        solve_cvar_drt_fleet(
            scenarios_df,
            max_total_fleet=max_total_fleet,
            alpha=alpha,
            risk_weight_lambda=float(lam),
            solver_cfg=solver_cfg,
        )
        for lam in lambdas
    ]
