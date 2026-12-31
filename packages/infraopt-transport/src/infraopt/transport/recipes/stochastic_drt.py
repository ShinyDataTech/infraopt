"""Recipe 2.11: Two-stage stochastic Demand-Responsive Transit (DRT) fleet sizing LP."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class StochasticDRTResult(BaseModel):
    status: str
    zone_fleet: dict[str, float]
    total_fleet_committed: float
    expected_total_cost_nzd: float
    expected_surge_cost_nzd: float
    vss_savings_nzd: float


def solve_stochastic_drt_fleet(
    scenarios_df: pd.DataFrame,
    trips_per_veh_h: float = 4.0,
    base_veh_cost_nzd: float = 85.0,
    surge_penalty_per_trip_nzd: float = 32.0,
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
        expr=sum(base_veh_cost_nzd * model.x[z] for z in model.Z)
        + sum(
            prob[w] * surge_penalty_per_trip_nzd * model.y[z, w]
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
            expected_total_cost_nzd=0.0,
            expected_surge_cost_nzd=0.0,
            vss_savings_nzd=0.0,
        )

    zone_fleet = {z: round(float(pyo.value(model.x[z])), 2) for z in model.Z}
    tot_fleet = sum(zone_fleet.values())
    exp_surge = sum(
        prob[w] * surge_penalty_per_trip_nzd * float(pyo.value(model.y[z, w]))
        for z in model.Z
        for w in model.W
    )
    exp_total = base_veh_cost_nzd * tot_fleet + exp_surge

    det_x = {
        z: sum(prob[w] * demand.get((z, w), 0.0) for w in scens) / trips_per_veh_h for z in zones
    }
    det_total = sum(det_x.values())
    if det_total > max_total_fleet and det_total > 0:
        scale = max_total_fleet / det_total
        det_x = {z: v * scale for z, v in det_x.items()}

    det_exp_cost = base_veh_cost_nzd * sum(det_x.values()) + sum(
        prob[w]
        * surge_penalty_per_trip_nzd
        * max(0.0, demand.get((z, w), 0.0) - trips_per_veh_h * det_x[z])
        for z in zones
        for w in scens
    )
    vss = max(0.0, det_exp_cost - exp_total)

    return StochasticDRTResult(
        status=meta.termination,
        zone_fleet=zone_fleet,
        total_fleet_committed=round(tot_fleet, 2),
        expected_total_cost_nzd=round(exp_total, 2),
        expected_surge_cost_nzd=round(exp_surge, 2),
        vss_savings_nzd=round(vss, 2),
    )
