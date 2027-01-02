"""Recipes 4.9 & 4.9b: DC Transmission Expansion Planning (TEP) MILP & budget/LMP frontier."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.power.recipes.dc_opf import solve_dc_opf
from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class TEPResult(BaseModel):
    status: str
    built_lines: list[str]
    annual_capex_dollar: float
    annual_opex_dollar: float
    total_annual_cost_dollar: float
    baseline_opex_dollar: float
    net_annual_savings_dollar: float
    candidate_flows_mw: dict[str, float]
    existing_flows_mw: dict[str, float]
    big_m_values: dict[str, float]


class TEPBudgetPoint(BaseModel):
    max_capex_budget_dollar: float
    status: str
    built_lines: list[str]
    annual_capex_dollar: float
    annual_opex_dollar: float
    total_annual_cost_dollar: float
    lmp_spread_after_dollar_mwh: float


class TEPFrontierReport(BaseModel):
    baseline_lmp_spread_dollar_mwh: float
    baseline_lmps_dollar_mwh: dict[str, float]
    optimal_tep: TEPResult
    post_tep_lmp_spread_dollar_mwh: float
    post_tep_lmps_dollar_mwh: dict[str, float]
    budget_frontier: list[TEPBudgetPoint]


def solve_transmission_expansion(
    buses_df: pd.DataFrame,
    existing_lines_df: pd.DataFrame,
    candidate_lines_df: pd.DataFrame,
    generators_df: pd.DataFrame,
    hours_per_year: float = 8760.0,
    base_mva: float = 100.0,
    max_angle_diff_rad: float = 1.57,
    max_capex_budget_dollar: float | None = None,
    solver_cfg: SolverConfig | None = None,
) -> TEPResult:
    """Select optimal candidate transmission lines minimizing annualized CapEx + OpEx."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=30.0, mip_rel_gap=0.01)

    active_exist = existing_lines_df.copy()
    if "status" in active_exist.columns:
        active_exist = active_exist[active_exist["status"].str.lower() == "in_service"]

    base_opf = solve_dc_opf(
        buses_df,
        existing_lines_df if "status" in existing_lines_df.columns else active_exist.assign(status="in_service"),
        generators_df,
        base_mva=base_mva,
        solver_cfg=cfg,
    )
    baseline_opex = base_opf.gen_cost_dollar_h * hours_per_year

    buses = buses_df["bus_id"].astype(str).tolist()
    exist_lines = active_exist["line_id"].astype(str).tolist()
    cand_lines = candidate_lines_df["line_id"].astype(str).tolist()
    gens = generators_df["gen_id"].astype(str).tolist()

    b_map = {str(r.bus_id): r for r in buses_df.itertuples(index=False)}
    el_map = {str(r.line_id): r for r in active_exist.itertuples(index=False)}
    cl_map = {str(r.line_id): r for r in candidate_lines_df.itertuples(index=False)}
    g_map = {str(r.gen_id): r for r in generators_df.itertuples(index=False)}

    slack_buses = [b for b in buses if str(b_map[b].bus_type).lower() == "slack"]
    if not slack_buses:
        raise ValueError("TEP requires a bus with bus_type == 'slack'.")
    slack_bus = slack_buses[0]

    model = pyo.ConcreteModel()
    model.B = pyo.Set(initialize=buses)
    model.LE = pyo.Set(initialize=exist_lines)
    model.LC = pyo.Set(initialize=cand_lines)
    model.G = pyo.Set(initialize=gens)

    model.p = pyo.Var(
        model.G, bounds=lambda _, g: (float(g_map[g].p_min_mw), float(g_map[g].p_max_mw))
    )
    model.theta = pyo.Var(model.B, bounds=(-max_angle_diff_rad, max_angle_diff_rad))
    model.fe = pyo.Var(
        model.LE, bounds=lambda _, lid: (-float(el_map[lid].limit_mw), float(el_map[lid].limit_mw))
    )
    model.fc = pyo.Var(
        model.LC, bounds=lambda _, k: (-float(cl_map[k].limit_mw), float(cl_map[k].limit_mw))
    )
    model.y = pyo.Var(model.LC, domain=pyo.Binary)

    capex_expr = sum(float(cl_map[k].annual_capex_dollar) * model.y[k] for k in model.LC)
    opex_expr = sum(
        hours_per_year * float(g_map[g].var_cost_dollar_mwh) * model.p[g] for g in model.G
    )
    model.obj = pyo.Objective(expr=capex_expr + opex_expr, sense=pyo.minimize)
    model.slack_ref = pyo.Constraint(expr=model.theta[slack_bus] == 0.0)
    if max_capex_budget_dollar is not None:
        model.capex_cap = pyo.Constraint(expr=capex_expr <= float(max_capex_budget_dollar))

    model.dc_exist = pyo.Constraint(
        model.LE,
        rule=lambda m, lid: m.fe[lid]
        == (base_mva / float(el_map[lid].x_pu))
        * (m.theta[str(el_map[lid].from_bus)] - m.theta[str(el_map[lid].to_bus)]),
    )

    model.dc_cand_ub = pyo.ConstraintList()
    model.dc_cand_lb = pyo.ConstraintList()
    model.fc_lim_ub = pyo.ConstraintList()
    model.fc_lim_lb = pyo.ConstraintList()
    big_m_map: dict[str, float] = {}

    for k in model.LC:
        cr = cl_map[k]
        b_sus = base_mva / float(cr.x_pu)
        m_k = b_sus * (2.0 * max_angle_diff_rad)
        big_m_map[k] = round(m_k, 1)
        fmax = float(cr.limit_mw)
        diff_expr = model.theta[str(cr.from_bus)] - model.theta[str(cr.to_bus)]
        model.dc_cand_ub.add(model.fc[k] - b_sus * diff_expr <= m_k * (1.0 - model.y[k]))
        model.dc_cand_lb.add(model.fc[k] - b_sus * diff_expr >= -m_k * (1.0 - model.y[k]))
        model.fc_lim_ub.add(model.fc[k] <= fmax * model.y[k])
        model.fc_lim_lb.add(model.fc[k] >= -fmax * model.y[k])

    def balance_rule(m, bus):
        gen_in = sum(m.p[g] for g in m.G if str(g_map[g].bus_id) == bus)
        load_out = float(b_map[bus].load_mw)
        out_e = sum(m.fe[lid] for lid in m.LE if str(el_map[lid].from_bus) == bus)
        in_e = sum(m.fe[lid] for lid in m.LE if str(el_map[lid].to_bus) == bus)
        out_c = sum(m.fc[k] for k in m.LC if str(cl_map[k].from_bus) == bus)
        in_c = sum(m.fc[k] for k in m.LC if str(cl_map[k].to_bus) == bus)
        return gen_in - load_out == (out_e - in_e) + (out_c - in_c)

    model.balance = pyo.Constraint(model.B, rule=balance_rule)

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return TEPResult(
            status=meta.termination,
            built_lines=[],
            annual_capex_dollar=0.0,
            annual_opex_dollar=0.0,
            total_annual_cost_dollar=0.0,
            baseline_opex_dollar=round(baseline_opex, 2),
            net_annual_savings_dollar=0.0,
            candidate_flows_mw={},
            existing_flows_mw={},
            big_m_values=big_m_map,
        )

    built = [k for k in model.LC if float(pyo.value(model.y[k])) > 0.5]
    c_flows = {k: round(float(pyo.value(model.fc[k])), 2) for k in built}
    e_flows = {lid: round(float(pyo.value(model.fe[lid])), 2) for lid in model.LE}
    cap_val = float(pyo.value(capex_expr))
    op_val = float(pyo.value(opex_expr))
    tot_val = cap_val + op_val

    return TEPResult(
        status=meta.termination,
        built_lines=built,
        annual_capex_dollar=round(cap_val, 2),
        annual_opex_dollar=round(op_val, 2),
        total_annual_cost_dollar=round(tot_val, 2),
        baseline_opex_dollar=round(baseline_opex, 2),
        net_annual_savings_dollar=round(baseline_opex - tot_val, 2),
        candidate_flows_mw=c_flows,
        existing_flows_mw=e_flows,
        big_m_values=big_m_map,
    )


def sweep_tep_budget_and_congestion(
    buses_df: pd.DataFrame,
    existing_lines_df: pd.DataFrame,
    candidate_lines_df: pd.DataFrame,
    generators_df: pd.DataFrame,
    max_capex_budgets_dollar: tuple[float, ...] = (
        0.0,
        1_000_000.0,
        1_800_000.0,
        2_800_000.0,
        4_500_000.0,
    ),
    hours_per_year: float = 8760.0,
    base_mva: float = 100.0,
    solver_cfg: SolverConfig | None = None,
) -> TEPFrontierReport:
    """Compare pre- vs. post-TEP nodal LMPs and sweep transmission CapEx budgets."""
    base_opf = solve_dc_opf(buses_df, existing_lines_df, generators_df, base_mva=base_mva, solver_cfg=solver_cfg)
    opt = solve_transmission_expansion(
        buses_df, existing_lines_df, candidate_lines_df, generators_df,
        hours_per_year=hours_per_year, base_mva=base_mva, solver_cfg=solver_cfg,
    )

    def _post_opf(built_ids: list[str]):
        if not built_ids:
            return base_opf
        add_df = candidate_lines_df[candidate_lines_df["line_id"].astype(str).isin(built_ids)].copy()
        add_df["status"] = "in_service"
        cols = [c for c in ["line_id", "from_bus", "to_bus", "x_pu", "limit_mw", "status"] if c in existing_lines_df.columns]
        merged = pd.concat([existing_lines_df[cols], add_df[cols]], ignore_index=True)
        return solve_dc_opf(buses_df, merged, generators_df, base_mva=base_mva, solver_cfg=solver_cfg)

    post_opt = _post_opf(opt.built_lines)
    pts: list[TEPBudgetPoint] = []
    for bdg in max_capex_budgets_dollar:
        rr = solve_transmission_expansion(
            buses_df, existing_lines_df, candidate_lines_df, generators_df,
            hours_per_year=hours_per_year, base_mva=base_mva,
            max_capex_budget_dollar=float(bdg), solver_cfg=solver_cfg,
        )
        pf = _post_opf(rr.built_lines)
        pts.append(
            TEPBudgetPoint(
                max_capex_budget_dollar=round(float(bdg), 2),
                status=rr.status,
                built_lines=rr.built_lines,
                annual_capex_dollar=rr.annual_capex_dollar,
                annual_opex_dollar=rr.annual_opex_dollar,
                total_annual_cost_dollar=rr.total_annual_cost_dollar,
                lmp_spread_after_dollar_mwh=pf.lmp_spread_dollar_mwh,
            )
        )

    return TEPFrontierReport(
        baseline_lmp_spread_dollar_mwh=base_opf.lmp_spread_dollar_mwh,
        baseline_lmps_dollar_mwh=base_opf.bus_lmps_dollar_mwh,
        optimal_tep=opt,
        post_tep_lmp_spread_dollar_mwh=post_opt.lmp_spread_dollar_mwh,
        post_tep_lmps_dollar_mwh=post_opt.bus_lmps_dollar_mwh,
        budget_frontier=pts,
    )
