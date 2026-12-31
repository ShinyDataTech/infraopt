"""Recipe 4.9: DC Transmission Expansion Planning (TEP) MILP with tight Big-M bounds."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class TEPResult(BaseModel):
    status: str
    built_lines: list[str]
    annual_capex_nzd: float
    annual_opex_nzd: float
    total_annual_cost_nzd: float
    candidate_flows_mw: dict[str, float]


def solve_transmission_expansion(
    buses_df: pd.DataFrame,
    existing_lines_df: pd.DataFrame,
    candidate_lines_df: pd.DataFrame,
    generators_df: pd.DataFrame,
    hours_per_year: float = 8760.0,
    base_mva: float = 100.0,
    max_angle_diff_rad: float = 1.57,
    solver_cfg: SolverConfig | None = None,
) -> TEPResult:
    """Select optimal candidate transmission lines minimizing annualized CapEx + OpEx."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=30.0, mip_rel_gap=0.01)

    buses = buses_df["bus_id"].astype(str).tolist()
    exist_lines = existing_lines_df["line_id"].astype(str).tolist()
    cand_lines = candidate_lines_df["line_id"].astype(str).tolist()
    gens = generators_df["gen_id"].astype(str).tolist()

    b_map = {str(r.bus_id): r for r in buses_df.itertuples(index=False)}
    el_map = {str(r.line_id): r for r in existing_lines_df.itertuples(index=False)}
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

    capex_expr = sum(float(cl_map[k].annual_capex_nzd) * model.y[k] for k in model.LC)
    opex_expr = sum(
        hours_per_year * float(g_map[g].var_cost_nzd_mwh) * model.p[g] for g in model.G
    )
    model.obj = pyo.Objective(expr=capex_expr + opex_expr, sense=pyo.minimize)
    model.slack_ref = pyo.Constraint(expr=model.theta[slack_bus] == 0.0)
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

    for k in model.LC:
        cr = cl_map[k]
        b_sus = base_mva / float(cr.x_pu)
        m_k = b_sus * (2.0 * max_angle_diff_rad)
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
            annual_capex_nzd=0.0,
            annual_opex_nzd=0.0,
            total_annual_cost_nzd=0.0,
            candidate_flows_mw={},
        )

    built = [k for k in model.LC if float(pyo.value(model.y[k])) > 0.5]
    c_flows = {k: round(float(pyo.value(model.fc[k])), 2) for k in built}
    cap_val = float(pyo.value(capex_expr))
    op_val = float(pyo.value(opex_expr))

    return TEPResult(
        status=meta.termination,
        built_lines=built,
        annual_capex_nzd=round(cap_val, 2),
        annual_opex_nzd=round(op_val, 2),
        total_annual_cost_nzd=round(cap_val + op_val, 2),
        candidate_flows_mw=c_flows,
    )
