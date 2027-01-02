"""Recipes 5.3 & 5.3b: Discrete steel catalog selection MILP (yield + Euler buckling & grouping)."""

import math

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model
from infraopt.structural.recipes.truss_sizing_lp import solve_truss_sizing_lp


class MemberSectionPlan(BaseModel):
    member_id: str
    section_id: str
    length_m: float
    mass_kg: float
    cost_dollar: float
    axial_force_kn: float
    capacity_kn: float
    utilization_pct: float
    governed_by: str


class SteelCatalogResult(BaseModel):
    status: str
    total_mass_kg: float
    total_cost_dollar: float
    total_embodied_carbon_kgco2e: float
    buckling_governed_count: int
    unique_sections_used: int
    plans: list[MemberSectionPlan]


class SteelComparisonReport(BaseModel):
    continuous_lp_mass_kg: float
    discrete_yield_only: SteelCatalogResult
    discrete_buckling: SteelCatalogResult
    discrete_grouped: SteelCatalogResult
    discrete_penalty_pct: float
    buckling_penalty_pct: float
    grouping_penalty_pct: float


def solve_steel_catalog_milp(
    nodes_df: pd.DataFrame,
    members_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    fy_mpa: float = 300.0,
    e_mpa: float = 200_000.0,
    phi: float = 0.90,
    epd_kgco2e_per_kg: float = 1.55,
    include_buckling: bool = True,
    group_by_member_group: bool = False,
    solver_cfg: SolverConfig | None = None,
) -> SteelCatalogResult:
    """Select optimal rolled steel sections minimizing tonnage, cost & embodied carbon."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=30.0, mip_rel_gap=0.01)

    nodes = nodes_df["node_id"].astype(str).tolist()
    members = members_df["member_id"].astype(str).tolist()
    sections = catalog_df["section_id"].astype(str).tolist()
    n_map = {str(r.node_id): r for r in nodes_df.itertuples(index=False)}
    m_map = {str(r.member_id): r for r in members_df.itertuples(index=False)}
    s_map = {str(r.section_id): r for r in catalog_df.itertuples(index=False)}

    has_cost = "cost_dollar_per_m" in catalog_df.columns
    length_m: dict[str, float] = {}
    dir_cos: dict[str, tuple[float, float]] = {}
    nt_cap: dict[str, float] = {
        s: phi * fy_mpa * float(s_map[s].area_mm2) * 1e-3 for s in sections
    }
    nc_cap: dict[tuple[str, str], float] = {}
    nc_gov: dict[tuple[str, str], str] = {}
    bar_mass: dict[tuple[str, str], float] = {}
    bar_cost: dict[tuple[str, str], float] = {}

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
            mass_ms = float(sr.mass_kg_per_m) * L
            bar_mass[(m, s)] = mass_ms
            bar_cost[(m, s)] = float(sr.cost_dollar_per_m) * L if has_cost else mass_ms * 4.10
            y_cap = phi * fy_mpa * float(sr.area_mm2) * 1e-3
            if include_buckling:
                n_cr = phi * (math.pi**2) * e_mpa * float(sr.i_min_mm4) / (L_mm**2) * 1e-3
                if n_cr < y_cap:
                    nc_cap[(m, s)] = n_cr
                    nc_gov[(m, s)] = "Euler_Buckling"
                else:
                    nc_cap[(m, s)] = y_cap
                    nc_gov[(m, s)] = "Comp_Yield"
            else:
                nc_cap[(m, s)] = y_cap
                nc_gov[(m, s)] = "Comp_Yield"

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

    if group_by_member_group and "member_group" in members_df.columns:
        model.grp_eq = pyo.ConstraintList()
        for _grp, sub in members_df.groupby("member_group"):
            g_mems = sub["member_id"].astype(str).tolist()
            if len(g_mems) > 1:
                m0 = g_mems[0]
                for m_other in g_mems[1:]:
                    for s in model.S:
                        model.grp_eq.add(model.y[m_other, s] == model.y[m0, s])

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
            total_cost_dollar=0.0,
            total_embodied_carbon_kgco2e=0.0,
            buckling_governed_count=0,
            unique_sections_used=0,
            plans=[],
        )

    plans: list[MemberSectionPlan] = []
    tot_mass = 0.0
    tot_cost = 0.0
    buck_cnt = 0
    used_secs: set[str] = set()
    for m in model.E:
        chosen = next(s for s in model.S if float(pyo.value(model.y[m, s])) > 0.5)
        used_secs.add(chosen)
        f_val = float(pyo.value(model.f[m]))
        if f_val >= 0:
            cap = nt_cap[chosen]
            gov = "Tension_Yield"
        else:
            cap = nc_cap[(m, chosen)]
            gov = nc_gov[(m, chosen)]
            if gov == "Euler_Buckling":
                buck_cnt += 1
        util = (abs(f_val) / cap) * 100.0 if cap > 0 else 0.0
        mass = bar_mass[(m, chosen)]
        cost = bar_cost[(m, chosen)]
        tot_mass += mass
        tot_cost += cost
        plans.append(
            MemberSectionPlan(
                member_id=m,
                section_id=chosen,
                length_m=round(length_m[m], 2),
                mass_kg=round(mass, 1),
                cost_dollar=round(cost, 2),
                axial_force_kn=round(f_val, 2),
                capacity_kn=round(cap, 2),
                utilization_pct=round(util, 1),
                governed_by=gov,
            )
        )

    return SteelCatalogResult(
        status=meta.termination,
        total_mass_kg=round(tot_mass, 1),
        total_cost_dollar=round(tot_cost, 2),
        total_embodied_carbon_kgco2e=round(tot_mass * epd_kgco2e_per_kg, 1),
        buckling_governed_count=buck_cnt,
        unique_sections_used=len(used_secs),
        plans=plans,
    )


def compare_continuous_vs_discrete_steel(
    nodes_df: pd.DataFrame,
    members_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    fy_mpa: float = 300.0,
    phi: float = 0.90,
    solver_cfg: SolverConfig | None = None,
) -> SteelComparisonReport:
    """Compare continuous LP, yield-only MILP, buckling MILP, and fabrication-grouped MILP."""
    lp_res = solve_truss_sizing_lp(
        nodes_df, members_df, allowable_stress_mpa=phi * fy_mpa, min_area_mm2=50.0
    )
    y_only = solve_steel_catalog_milp(
        nodes_df, members_df, catalog_df, fy_mpa=fy_mpa, phi=phi,
        include_buckling=False, group_by_member_group=False, solver_cfg=solver_cfg,
    )
    buck = solve_steel_catalog_milp(
        nodes_df, members_df, catalog_df, fy_mpa=fy_mpa, phi=phi,
        include_buckling=True, group_by_member_group=False, solver_cfg=solver_cfg,
    )
    grouped = solve_steel_catalog_milp(
        nodes_df, members_df, catalog_df, fy_mpa=fy_mpa, phi=phi,
        include_buckling=True, group_by_member_group=True, solver_cfg=solver_cfg,
    )

    m_lp = lp_res.total_mass_kg
    disc_pen = ((y_only.total_mass_kg - m_lp) / m_lp * 100.0) if m_lp > 0 else 0.0
    buck_pen = ((buck.total_mass_kg - y_only.total_mass_kg) / y_only.total_mass_kg * 100.0) if y_only.total_mass_kg > 0 else 0.0
    grp_pen = ((grouped.total_mass_kg - buck.total_mass_kg) / buck.total_mass_kg * 100.0) if buck.total_mass_kg > 0 else 0.0

    return SteelComparisonReport(
        continuous_lp_mass_kg=m_lp,
        discrete_yield_only=y_only,
        discrete_buckling=buck,
        discrete_grouped=grouped,
        discrete_penalty_pct=round(disc_pen, 1),
        buckling_penalty_pct=round(buck_pen, 1),
        grouping_penalty_pct=round(grp_pen, 1),
    )
