"""Recipe 4.3: DC Optimal Power Flow (DC-OPF) with nodal LMP extraction and VoLL slack."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class DCOPFResult(BaseModel):
    status: str
    total_cost_nzd_h: float
    dispatch_mw: dict[str, float]
    line_flows_mw: dict[str, float]
    congested_lines: list[str]
    bus_lmps_nzd_mwh: dict[str, float]


def solve_dc_opf(
    buses_df: pd.DataFrame,
    lines_df: pd.DataFrame,
    generators_df: pd.DataFrame,
    base_mva: float = 100.0,
    voll_nzd_mwh: float = 10_000.0,
    solver_cfg: SolverConfig | None = None,
) -> DCOPFResult:
    """Solve DC-OPF (LP) and extract line flows, congestion flags, and nodal LMPs."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    buses = buses_df["bus_id"].astype(str).tolist()
    active_lines = lines_df[lines_df["status"].str.lower() == "in_service"]
    lines = active_lines["line_id"].astype(str).tolist()
    gens = generators_df["gen_id"].astype(str).tolist()

    b_map = {str(r.bus_id): r for r in buses_df.itertuples(index=False)}
    l_map = {str(r.line_id): r for r in active_lines.itertuples(index=False)}
    g_map = {str(r.gen_id): r for r in generators_df.itertuples(index=False)}

    slack_buses = [b for b in buses if str(b_map[b].bus_type).lower() == "slack"]
    if not slack_buses:
        raise ValueError("DC-OPF requires a bus with bus_type == 'slack'.")
    slack_bus = slack_buses[0]

    model = pyo.ConcreteModel()
    model.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    model.B = pyo.Set(initialize=buses)
    model.L = pyo.Set(initialize=lines)
    model.G = pyo.Set(initialize=gens)

    model.p = pyo.Var(
        model.G, bounds=lambda _, g: (float(g_map[g].p_min_mw), float(g_map[g].p_max_mw))
    )
    model.shed = pyo.Var(model.B, domain=pyo.NonNegativeReals)
    model.theta = pyo.Var(model.B, bounds=(-3.14159, 3.14159))
    model.f = pyo.Var(
        model.L, bounds=lambda _, lid: (-float(l_map[lid].limit_mw), float(l_map[lid].limit_mw))
    )

    model.obj = pyo.Objective(
        expr=sum(float(g_map[g].var_cost_nzd_mwh) * model.p[g] for g in model.G)
        + sum(voll_nzd_mwh * model.shed[b] for b in model.B),
        sense=pyo.minimize,
    )
    model.slack_ref = pyo.Constraint(expr=model.theta[slack_bus] == 0.0)
    model.dc_flow = pyo.Constraint(
        model.L,
        rule=lambda m, lid: m.f[lid]
        == (base_mva / float(l_map[lid].x_pu))
        * (m.theta[str(l_map[lid].from_bus)] - m.theta[str(l_map[lid].to_bus)]),
    )

    def balance_rule(m, bus):
        gen_in = sum(m.p[g] for g in m.G if str(g_map[g].bus_id) == bus)
        load_out = float(b_map[bus].load_mw)
        flow_out = sum(m.f[lid] for lid in m.L if str(l_map[lid].from_bus) == bus)
        flow_in = sum(m.f[lid] for lid in m.L if str(l_map[lid].to_bus) == bus)
        return gen_in + m.shed[bus] - load_out == flow_out - flow_in

    model.balance = pyo.Constraint(model.B, rule=balance_rule)

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return DCOPFResult(
            status=meta.termination,
            total_cost_nzd_h=0.0,
            dispatch_mw={},
            line_flows_mw={},
            congested_lines=[],
            bus_lmps_nzd_mwh={},
        )

    dispatch = {g: round(float(pyo.value(model.p[g])), 2) for g in model.G}
    flows = {lid: round(float(pyo.value(model.f[lid])), 2) for lid in model.L}
    congested = [lid for lid in model.L if abs(flows[lid]) >= 0.99 * float(l_map[lid].limit_mw)]
    lmps = {
        b: round(float(model.dual[model.balance[b]]), 2)
        for b in model.B
        if model.balance[b] in model.dual
    }

    return DCOPFResult(
        status=meta.termination,
        total_cost_nzd_h=round(float(pyo.value(model.obj)), 2),
        dispatch_mw=dispatch,
        line_flows_mw=flows,
        congested_lines=congested,
        bus_lmps_nzd_mwh=lmps,
    )
