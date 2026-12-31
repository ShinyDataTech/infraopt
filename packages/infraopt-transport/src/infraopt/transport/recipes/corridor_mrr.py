"""Recipe 2.9: 10-year pavement & bridge corridor MR&R portfolio MILP."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class MRRPlanItem(BaseModel):
    segment_id: str
    year: int
    treatment: str
    cost_nzd: float


class CorridorMRRResult(BaseModel):
    status: str
    avg_final_pci: float
    total_spend_nzd: float
    total_mobilization_nzd: float
    interventions: list[MRRPlanItem]


def solve_corridor_mrr(
    segments_df: pd.DataFrame,
    treatments_df: pd.DataFrame,
    annual_budget_nzd: float,
    horizon_years: int = 10,
    min_pci: float = 40.0,
    mobilization_cost_per_corridor: float = 35_000.0,
    solver_cfg: SolverConfig | None = None,
) -> CorridorMRRResult:
    """Optimize a multi-year pavement/bridge MR&R program with corridor bundling."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=30.0, mip_rel_gap=0.01)

    segs = segments_df["segment_id"].astype(str).tolist()
    treats = treatments_df["treatment"].astype(str).tolist()
    corridors = sorted(segments_df["corridor_id"].astype(str).unique().tolist())

    seg_map = {str(r.segment_id): r for r in segments_df.itertuples(index=False)}
    tr_map = {str(r.treatment): r for r in treatments_df.itertuples(index=False)}

    model = pyo.ConcreteModel()
    model.I = pyo.Set(initialize=segs)
    model.T = pyo.RangeSet(1, horizon_years)
    model.A = pyo.Set(initialize=treats)
    model.G = pyo.Set(initialize=corridors)

    model.x = pyo.Var(model.I, model.T, model.A, domain=pyo.Binary)
    model.z = pyo.Var(model.G, model.T, domain=pyo.Binary)
    model.pci = pyo.Var(model.I, model.T, bounds=(min_pci, 100.0))

    model.obj = pyo.Objective(
        expr=sum(float(seg_map[i].lane_km) * model.pci[i, t] for i in model.I for t in model.T)
        - 0.0001
        * mobilization_cost_per_corridor
        * sum(model.z[g, t] for g in model.G for t in model.T),
        sense=pyo.maximize,
    )
    model.one_act = pyo.Constraint(
        model.I, model.T, rule=lambda m, i, t: sum(m.x[i, t, a] for a in m.A) == 1
    )

    def pci_rule(m, i, t):
        prev_pci = float(seg_map[i].initial_pci) if t == 1 else m.pci[i, t - 1]
        decay = float(seg_map[i].annual_decay_pci)
        jump = sum(float(tr_map[a].pci_jump) * m.x[i, t, a] for a in m.A)
        return m.pci[i, t] <= prev_pci - decay + jump

    model.pci_dyn = pyo.Constraint(model.I, model.T, rule=pci_rule)

    def budget_rule(m, t):
        treat_cost = sum(
            float(tr_map[a].cost_per_lane_km) * float(seg_map[i].lane_km) * m.x[i, t, a]
            for i in m.I
            for a in m.A
        )
        mob_cost = mobilization_cost_per_corridor * sum(m.z[g, t] for g in m.G)
        return treat_cost + mob_cost <= annual_budget_nzd

    model.budget = pyo.Constraint(model.T, rule=budget_rule)

    active_treats = [a for a in treats if float(tr_map[a].cost_per_lane_km) > 0.0]
    model.mob_link = pyo.ConstraintList()
    for i in model.I:
        g = str(seg_map[i].corridor_id)
        for t in model.T:
            for a in active_treats:
                model.mob_link.add(model.x[i, t, a] <= model.z[g, t])

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return CorridorMRRResult(
            status=meta.termination,
            avg_final_pci=0.0,
            total_spend_nzd=0.0,
            total_mobilization_nzd=0.0,
            interventions=[],
        )

    interventions: list[MRRPlanItem] = []
    tot_treat = 0.0
    for i in model.I:
        for t in model.T:
            for a in active_treats:
                if float(pyo.value(model.x[i, t, a])) > 0.5:
                    c = float(tr_map[a].cost_per_lane_km) * float(seg_map[i].lane_km)
                    tot_treat += c
                    interventions.append(
                        MRRPlanItem(segment_id=i, year=int(t), treatment=a, cost_nzd=round(c, 2))
                    )

    tot_mob = sum(
        mobilization_cost_per_corridor
        for g in model.G
        for t in model.T
        if float(pyo.value(model.z[g, t])) > 0.5
    )
    avg_final = sum(float(pyo.value(model.pci[i, horizon_years])) for i in model.I) / len(segs)

    return CorridorMRRResult(
        status=meta.termination,
        avg_final_pci=round(avg_final, 1),
        total_spend_nzd=round(tot_treat + tot_mob, 2),
        total_mobilization_nzd=round(tot_mob, 2),
        interventions=interventions,
    )
