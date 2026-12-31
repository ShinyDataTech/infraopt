"""Recipe 5.3: Discrete rolled steel section catalog selection MILP (yield + Euler buckling)."""

import math

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class MemberSectionPlan(BaseModel):
    member_id: str
    section_id: str
    length_m: float
    mass_kg: float
    axial_force_kn: float
    utilization_pct: float


class SteelCatalogResult(BaseModel):
    status: str
    total_mass_kg: float
    total_embodied_carbon_kgco2e: float
    plans: list[MemberSectionPlan]


def solve_steel_catalog_milp(
    nodes_df: pd.DataFrame,
    members_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    fy_mpa: float = 300.0,
    e_mpa: float = 200_000.0,
    phi: float = 0.90,
    epd_kgco2e_per_kg: float = 1.55,
    solver_cfg: SolverConfig | None = None,
) -> SteelCatalogResult:
    """Select optimal rolled steel sections minimizing tonnage & embodied carbon."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=30.0, mip_rel_gap=0.01)

    nodes = nodes_df["node_id"].astype(str).tolist()
    members = members_df["member_id"].astype(str).tolist()
    sections = catalog_df["section_id"].astype(str).tolist()
    n_map = {str(r.node_id): r for r in nodes_df.itertuples(index=False)}
    m_map = {str(r.member_id): r for r in members_df.itertuples(index=False)}
    s_map = {str(r.section_id): r for r in catalog_df.itertuples(index=False)}

    length_m: dict[str, float] = {}
    dir_cos: dict[str, tuple[float, float]] = {}
    nt_cap: dict[str, float] = {
        s: phi * fy_mpa * float(s_map[s].area_mm2) * 1e-3 for s in sections
    }
    nc_cap: dict[tuple[str, str], float] = {}
    bar_mass: dict[tuple[str, str], float] = {}

    for m in members:
        mr = m_map[m]
        n1, n2 = n_map[str(mr.from_node)], n_map[str(mr.to_node)]
        dx = float(n2.x_m) - float(n1.x_m)
        dy = float(n2.y_m) - float(n1.y_m)
        L = math.hypot(dx, dy)
        length_m[m] = L
        dir_cos[m] = (dx / L, dy / L)
        L_mm = L * 1000.0
        for s in sections:
            sr = s_map[s]
            bar_mass[(m, s)] = float(sr.mass_kg_per_m) * L
            n_cr = (math.pi**2) * e_mpa * float(sr.i_min_mm4) / (L_mm**2) * 1e-3
            nc_cap[(m, s)] = phi * min(fy_mpa * float(sr.area_mm2) * 1e-3, n_cr)

    reactions: list[tuple[str, str]] = []
    for nid in nodes:
        if bool(n_map[nid].fix_x):
            reactions.append((nid, "x"))
        if bool(n_map[nid].fix_y):
            reactions.append((nid, "y"))

    model = pyo.ConcreteModel()
    model.E = pyo.Set(initialize=members)
    model.S = pyo.Set(initialize=sections)
    model.N = pyo.Set(initialize=nodes)
    model.R_idx = pyo.Set(initialize=reactions, dimen=2)
    model.y = pyo.Var(model.E, model.S, domain=pyo.Binary)
    model.f = pyo.Var(model.E, domain=pyo.Reals)
    model.R = pyo.Var(model.R_idx, domain=pyo.Reals)

    model.obj = pyo.Objective(
        expr=sum(bar_mass[(m, s)] * model.y[m, s] for m in model.E for s in model.S),
        sense=pyo.minimize,
    )
    model.one_sec = pyo.Constraint(
        model.E, rule=lambda mod, m: sum(mod.y[m, s] for s in mod.S) == 1
    )
    model.tens_lim = pyo.Constraint(
        model.E, rule=lambda mod, m: mod.f[m] <= sum(nt_cap[s] * mod.y[m, s] for s in mod.S)
    )
    model.comp_lim = pyo.Constraint(
        model.E, rule=lambda mod, m: -mod.f[m] <= sum(nc_cap[(m, s)] * mod.y[m, s] for s in mod.S)
    )

    def eq_axis(mod, nid, axis_idx):
        total = 0.0
        for m in mod.E:
            mr = m_map[m]
            c_val = dir_cos[m][axis_idx]
            if str(mr.from_node) == nid:
                total += c_val * mod.f[m]
            elif str(mr.to_node) == nid:
                total -= c_val * mod.f[m]
        key = (nid, "x" if axis_idx == 0 else "y")
        if key in mod.R_idx:
            total += mod.R[key]
        rhs = -float(n_map[nid].fx_kn if axis_idx == 0 else n_map[nid].fy_kn)
        return total == rhs

    model.eq_x = pyo.Constraint(model.N, rule=lambda mod, nid: eq_axis(mod, nid, 0))
    model.eq_y = pyo.Constraint(model.N, rule=lambda mod, nid: eq_axis(mod, nid, 1))

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return SteelCatalogResult(
            status=meta.termination,
            total_mass_kg=0.0,
            total_embodied_carbon_kgco2e=0.0,
            plans=[],
        )

    plans: list[MemberSectionPlan] = []
    tot_mass = 0.0
    for m in model.E:
        chosen = next(s for s in model.S if float(pyo.value(model.y[m, s])) > 0.5)
        f_val = float(pyo.value(model.f[m]))
        cap = nt_cap[chosen] if f_val >= 0 else nc_cap[(m, chosen)]
        util = (abs(f_val) / cap) * 100.0 if cap > 0 else 0.0
        mass = bar_mass[(m, chosen)]
        tot_mass += mass
        plans.append(
            MemberSectionPlan(
                member_id=m,
                section_id=chosen,
                length_m=round(length_m[m], 2),
                mass_kg=round(mass, 1),
                axial_force_kn=round(f_val, 2),
                utilization_pct=round(util, 1),
            )
        )

    return SteelCatalogResult(
        status=meta.termination,
        total_mass_kg=round(tot_mass, 1),
        total_embodied_carbon_kgco2e=round(tot_mass * epd_kgco2e_per_kg, 1),
        plans=plans,
    )
