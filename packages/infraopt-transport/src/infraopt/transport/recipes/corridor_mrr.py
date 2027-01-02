"""Recipe 2.9: 10-year pavement & bridge corridor MR&R portfolio MILP + bundling comparison."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class MRRPlanItem(BaseModel):
    segment_id: str
    year: int
    treatment: str
    cost_dollar: float


class CorridorMRRResult(BaseModel):
    status: str
    avg_final_pci: float
    total_spend_dollar: float
    total_mobilization_dollar: float
    interventions: list[MRRPlanItem]


class BundlingComparisonResult(BaseModel):
    bundled: CorridorMRRResult
    unbundled: CorridorMRRResult
    mobilization_savings_dollar: float
    total_spend_diff_dollar: float
    pci_delta: float


class MRRBudgetSweepPoint(BaseModel):
    annual_budget_dollar: float
    status: str
    avg_final_pci: float
    total_spend_dollar: float
    total_mobilization_dollar: float
    num_interventions: int


def solve_corridor_mrr(
    segments_df: pd.DataFrame,
    treatments_df: pd.DataFrame,
    annual_budget_dollar: float,
    horizon_years: int = 10,
    min_pci: float = 40.0,
    mobilization_cost_per_corridor: float = 35_000.0,
    bundle_by_corridor: bool = True,
    solver_cfg: SolverConfig | None = None,
) -> CorridorMRRResult:
    """Optimize a multi-year pavement/bridge MR&R program with optional corridor bundling."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=30.0, mip_rel_gap=0.01)

    segs = segments_df["segment_id"].astype(str).tolist()
    treats = treatments_df["treatment"].astype(str).tolist()
    seg_map = {str(r.segment_id): r for r in segments_df.itertuples(index=False)}
    tr_map = {str(r.treatment): r for r in treatments_df.itertuples(index=False)}

    # When unbundled, each segment acts as its own mobilization group
    group_of = {
        i: (str(seg_map[i].corridor_id) if bundle_by_corridor else i) for i in segs
    }
    groups = sorted(set(group_of.values()))

    model = pyo.ConcreteModel()
    model.I = pyo.Set(initialize=segs)
    model.T = pyo.RangeSet(1, horizon_years)
    model.A = pyo.Set(initialize=treats)
    model.G = pyo.Set(initialize=groups)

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
        return treat_cost + mob_cost <= annual_budget_dollar

    model.budget = pyo.Constraint(model.T, rule=budget_rule)

    active_treats = [a for a in treats if float(tr_map[a].cost_per_lane_km) > 0.0]
    model.mob_link = pyo.ConstraintList()
    for i in model.I:
        g = group_of[i]
        for t in model.T:
            for a in active_treats:
                model.mob_link.add(model.x[i, t, a] <= model.z[g, t])

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return CorridorMRRResult(
            status=meta.termination,
            avg_final_pci=0.0,
            total_spend_dollar=0.0,
            total_mobilization_dollar=0.0,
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
                        MRRPlanItem(segment_id=i, year=int(t), treatment=a, cost_dollar=round(c, 2))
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
        total_spend_dollar=round(tot_treat + tot_mob, 2),
        total_mobilization_dollar=round(tot_mob, 2),
        interventions=interventions,
    )


def compare_bundled_vs_unbundled_mrr(
    segments_df: pd.DataFrame,
    treatments_df: pd.DataFrame,
    annual_budget_dollar: float,
    horizon_years: int = 10,
    min_pci: float = 40.0,
    mobilization_cost_per_corridor: float = 35_000.0,
    solver_cfg: SolverConfig | None = None,
) -> BundlingComparisonResult:
    """Compare corridor-bundled mobilization vs. standalone segment-by-segment scheduling."""
    bundled = solve_corridor_mrr(
        segments_df, treatments_df, annual_budget_dollar,
        horizon_years=horizon_years, min_pci=min_pci,
        mobilization_cost_per_corridor=mobilization_cost_per_corridor,
        bundle_by_corridor=True, solver_cfg=solver_cfg,
    )
    unbundled = solve_corridor_mrr(
        segments_df, treatments_df, annual_budget_dollar,
        horizon_years=horizon_years, min_pci=min_pci,
        mobilization_cost_per_corridor=mobilization_cost_per_corridor,
        bundle_by_corridor=False, solver_cfg=solver_cfg,
    )
    return BundlingComparisonResult(
        bundled=bundled,
        unbundled=unbundled,
        mobilization_savings_dollar=round(
            unbundled.total_mobilization_dollar - bundled.total_mobilization_dollar, 2
        ),
        total_spend_diff_dollar=round(
            unbundled.total_spend_dollar - bundled.total_spend_dollar, 2
        ),
        pci_delta=round(bundled.avg_final_pci - unbundled.avg_final_pci, 2),
    )


def sweep_mrr_budget(
    segments_df: pd.DataFrame,
    treatments_df: pd.DataFrame,
    budgets_dollar: tuple[float, ...] = (300_000.0, 400_000.0, 500_000.0, 600_000.0, 750_000.0),
    horizon_years: int = 10,
    min_pci: float = 40.0,
    mobilization_cost_per_corridor: float = 35_000.0,
    solver_cfg: SolverConfig | None = None,
) -> list[MRRBudgetSweepPoint]:
    """Sweep annual capital budget to trace final corridor PCI response curve."""
    out: list[MRRBudgetSweepPoint] = []
    for b in budgets_dollar:
        res = solve_corridor_mrr(
            segments_df, treatments_df, float(b),
            horizon_years=horizon_years, min_pci=min_pci,
            mobilization_cost_per_corridor=mobilization_cost_per_corridor,
            bundle_by_corridor=True, solver_cfg=solver_cfg,
        )
        out.append(
            MRRBudgetSweepPoint(
                annual_budget_dollar=float(b),
                status=res.status,
                avg_final_pci=res.avg_final_pci,
                total_spend_dollar=res.total_spend_dollar,
                total_mobilization_dollar=res.total_mobilization_dollar,
                num_interventions=len(res.interventions),
            )
        )
    return out
