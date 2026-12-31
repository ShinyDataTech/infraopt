"""Recipe 4.1: Sustainable concrete & asphalt mix blending LP with dual extraction."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel, Field

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class MixBlendResult(BaseModel):
    status: str
    cost_per_m3: float
    carbon_per_m3: float
    mix_kg_m3: dict[str, float]
    carbon_shadow_price: float | None = Field(
        default=None,
        description="Marginal cost change ($) per +1 kgCO2e/m3 carbon allowance",
    )
    binding_constraints: list[str]


def solve_mix_blending(
    materials_df: pd.DataFrame,
    specs_df: pd.DataFrame,
    target_mass_kg_m3: float = 2400.0,
    max_carbon_kg_m3: float = 260.0,
    solver_cfg: SolverConfig | None = None,
) -> MixBlendResult:
    """Minimize delivered mix cost per m3 subject to yield, carbon cap, and quality specs."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    model = pyo.ConcreteModel()
    model.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)

    mats = materials_df["material_id"].astype(str).tolist()
    model.M = pyo.Set(initialize=mats)

    indexed = materials_df.copy()
    indexed["material_id"] = indexed["material_id"].astype(str)
    indexed = indexed.set_index("material_id")

    cost = indexed["cost_per_kg"].astype(float).to_dict()
    carbon = indexed["carbon_per_kg"].astype(float).to_dict()
    ub = indexed["max_kg_m3"].astype(float).to_dict()

    model.x = pyo.Var(model.M, domain=pyo.NonNegativeReals, bounds=lambda _, m: (0.0, ub[m]))
    model.obj = pyo.Objective(
        expr=sum(cost[m] * model.x[m] for m in model.M), sense=pyo.minimize
    )
    model.mass_balance = pyo.Constraint(
        expr=sum(model.x[m] for m in model.M) == float(target_mass_kg_m3)
    )
    model.carbon_cap = pyo.Constraint(
        expr=sum(carbon[m] * model.x[m] for m in model.M) <= float(max_carbon_kg_m3)
    )

    model.specs = pyo.ConstraintList()
    spec_names: list[str] = []
    for row in specs_df.itertuples(index=False):
        attr = str(row.attr)
        attr_vals = indexed[attr].astype(float).to_dict()
        expr = sum(attr_vals[m] * model.x[m] for m in model.M)
        if pd.notna(row.min_val):
            model.specs.add(expr >= float(row.min_val))
            spec_names.append(f"{attr}_min")
        if pd.notna(row.max_val):
            model.specs.add(expr <= float(row.max_val))
            spec_names.append(f"{attr}_max")

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return MixBlendResult(
            status=meta.termination,
            cost_per_m3=0.0,
            carbon_per_m3=0.0,
            mix_kg_m3={},
            carbon_shadow_price=None,
            binding_constraints=[],
        )

    mix = {m: round(float(pyo.value(model.x[m])), 2) for m in model.M}
    total_cost = float(pyo.value(model.obj))
    total_carbon = sum(carbon[m] * float(pyo.value(model.x[m])) for m in model.M)

    carbon_dual = (
        float(model.dual[model.carbon_cap]) if model.carbon_cap in model.dual else None
    )

    binding: list[str] = []
    if abs(total_carbon - max_carbon_kg_m3) <= 1e-4:
        binding.append("carbon_cap")
    for idx, name in enumerate(spec_names, start=1):
        c = model.specs[idx]
        slack = c.lslack() if c.has_lb() else c.uslack()
        if abs(float(pyo.value(slack))) <= 1e-4:
            binding.append(name)

    return MixBlendResult(
        status=meta.termination,
        cost_per_m3=round(total_cost, 2),
        carbon_per_m3=round(total_carbon, 2),
        mix_kg_m3=mix,
        carbon_shadow_price=round(carbon_dual, 4) if carbon_dual is not None else None,
        binding_constraints=binding,
    )


class ElasticBlendDiagnostics(BaseModel):
    status: str
    min_carbon_violation_kg_m3: float
    min_achievable_carbon_kg_m3: float
    spec_violations: dict[str, float]
    suggested_mix_kg_m3: dict[str, float]


def solve_elastic_mix_blending(
    materials_df: pd.DataFrame,
    specs_df: pd.DataFrame,
    target_mass_kg_m3: float = 2400.0,
    max_carbon_kg_m3: float = 260.0,
    solver_cfg: SolverConfig | None = None,
) -> ElasticBlendDiagnostics:
    """Relax carbon and quality bounds with non-negative slacks to diagnose infeasibility."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    model = pyo.ConcreteModel()
    mats = materials_df["material_id"].astype(str).tolist()
    model.M = pyo.Set(initialize=mats)
    indexed = materials_df.copy()
    indexed["material_id"] = indexed["material_id"].astype(str)
    indexed = indexed.set_index("material_id")

    carbon = indexed["carbon_per_kg"].astype(float).to_dict()
    ub = indexed["max_kg_m3"].astype(float).to_dict()

    model.x = pyo.Var(model.M, domain=pyo.NonNegativeReals, bounds=lambda _, m: (0.0, ub[m]))
    model.s_carbon = pyo.Var(domain=pyo.NonNegativeReals)
    model.mass_balance = pyo.Constraint(
        expr=sum(model.x[m] for m in model.M) == float(target_mass_kg_m3)
    )
    model.carbon_cap = pyo.Constraint(
        expr=sum(carbon[m] * model.x[m] for m in model.M) <= float(max_carbon_kg_m3) + model.s_carbon
    )

    model.specs = pyo.ConstraintList()
    model.spec_slacks = pyo.VarList(domain=pyo.NonNegativeReals)
    slack_names: list[tuple[str, pyo.Var]] = []
    for row in specs_df.itertuples(index=False):
        attr = str(row.attr)
        attr_vals = indexed[attr].astype(float).to_dict()
        expr = sum(attr_vals[m] * model.x[m] for m in model.M)
        if pd.notna(row.min_val):
            sv = model.spec_slacks.add()
            model.specs.add(expr + sv >= float(row.min_val))
            slack_names.append((f"{attr}_min", sv))
        if pd.notna(row.max_val):
            sv = model.spec_slacks.add()
            model.specs.add(expr - sv <= float(row.max_val))
            slack_names.append((f"{attr}_max", sv))

    model.obj = pyo.Objective(
        expr=model.s_carbon + 100.0 * sum(sv for _, sv in slack_names),
        sense=pyo.minimize,
    )
    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return ElasticBlendDiagnostics(
            status=meta.termination,
            min_carbon_violation_kg_m3=0.0,
            min_achievable_carbon_kg_m3=0.0,
            spec_violations={},
            suggested_mix_kg_m3={},
        )

    c_viol = float(pyo.value(model.s_carbon))
    achievable = sum(carbon[m] * float(pyo.value(model.x[m])) for m in model.M)
    spec_viols = {
        name: round(float(pyo.value(sv)), 4)
        for name, sv in slack_names
        if float(pyo.value(sv)) > 1e-4
    }
    mix = {m: round(float(pyo.value(model.x[m])), 2) for m in model.M}
    return ElasticBlendDiagnostics(
        status="diagnosed" if (c_viol > 1e-4 or spec_viols) else "feasible",
        min_carbon_violation_kg_m3=round(c_viol, 2),
        min_achievable_carbon_kg_m3=round(achievable, 2),
        spec_violations=spec_viols,
        suggested_mix_kg_m3=mix,
    )


def sweep_carbon_abatement_curve(
    materials_df: pd.DataFrame,
    specs_df: pd.DataFrame,
    carbon_caps: list[float],
    target_mass_kg_m3: float = 2400.0,
    solver_cfg: SolverConfig | None = None,
) -> list[dict[str, float | str]]:
    """Sweep embodied carbon caps and record cost, shadow price, and MAC ($/tCO2e)."""
    rows: list[dict[str, float | str]] = []
    for cap in carbon_caps:
        res = solve_mix_blending(
            materials_df,
            specs_df,
            target_mass_kg_m3=target_mass_kg_m3,
            max_carbon_kg_m3=float(cap),
            solver_cfg=solver_cfg,
        )
        mac = (
            round(-res.carbon_shadow_price * 1000.0, 2)
            if res.carbon_shadow_price is not None and res.status.lower() == "optimal"
            else 0.0
        )
        rows.append(
            {
                "carbon_cap_kg_m3": round(float(cap), 1),
                "status": res.status,
                "cost_per_m3": res.cost_per_m3,
                "carbon_per_m3": res.carbon_per_m3,
                "shadow_price_dollar_per_kg": res.carbon_shadow_price if res.carbon_shadow_price is not None else 0.0,
                "marginal_abatement_dollar_per_t": mac,
                "binding": ", ".join(res.binding_constraints),
            }
        )
    return rows
