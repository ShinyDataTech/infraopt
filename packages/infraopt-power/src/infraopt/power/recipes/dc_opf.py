"""Recipes 4.3 & 4.3b: DC-OPF, nodal LMPs, congestion rent, limit sweep, and N-1 screening."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.power.recipes.economic_dispatch import solve_economic_dispatch
from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class DCOPFResult(BaseModel):
    status: str
    total_cost_dollar_h: float
    gen_cost_dollar_h: float
    load_shed_mw: float
    congestion_rent_dollar_h: float
    lmp_spread_dollar_mwh: float
    dispatch_mw: dict[str, float]
    line_flows_mw: dict[str, float]
    line_loading_pct: dict[str, float]
    bus_angles_rad: dict[str, float]
    congested_lines: list[str]
    bus_lmps_dollar_mwh: dict[str, float]


class N1OutageItem(BaseModel):
    outaged_line_id: str
    status: str
    total_cost_dollar_h: float
    load_shed_mw: float
    max_lmp_dollar_mwh: float
    congested_lines: list[str]


class CorridorSweepPoint(BaseModel):
    line_id: str
    limit_mw: float
    total_cost_dollar_h: float
    lmp_spread_dollar_mwh: float
    congestion_rent_dollar_h: float
    congested: bool


class DCOPFCongestionAnalysis(BaseModel):
    unconstrained_ed_cost_dollar_h: float
    dc_opf_cost_dollar_h: float
    redispatch_cost_dollar_h: float
    base_result: DCOPFResult
    n1_screen: list[N1OutageItem]
    corridor_sweep: list[CorridorSweepPoint]


def solve_dc_opf(
    buses_df: pd.DataFrame,
    lines_df: pd.DataFrame,
    generators_df: pd.DataFrame,
    base_mva: float = 100.0,
    voll_dollar_mwh: float = 10_000.0,
    solver_cfg: SolverConfig | None = None,
) -> DCOPFResult:
    """Solve DC-OPF (LP) and extract line flows, congestion rent, angles, and nodal LMPs."""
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

    gen_cost_expr = sum(float(g_map[g].var_cost_dollar_mwh) * model.p[g] for g in model.G)
    shed_cost_expr = sum(voll_dollar_mwh * model.shed[b] for b in model.B)
    model.obj = pyo.Objective(expr=gen_cost_expr + shed_cost_expr, sense=pyo.minimize)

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
            total_cost_dollar_h=0.0,
            gen_cost_dollar_h=0.0,
            load_shed_mw=0.0,
            congestion_rent_dollar_h=0.0,
            lmp_spread_dollar_mwh=0.0,
            dispatch_mw={},
            line_flows_mw={},
            line_loading_pct={},
            bus_angles_rad={},
            congested_lines=[],
            bus_lmps_dollar_mwh={},
        )

    dispatch = {g: round(float(pyo.value(model.p[g])), 2) for g in model.G}
    flows = {lid: round(float(pyo.value(model.f[lid])), 2) for lid in model.L}
    loading = {
        lid: round((abs(flows[lid]) / float(l_map[lid].limit_mw)) * 100.0, 1)
        for lid in model.L
    }
    angles = {b: round(float(pyo.value(model.theta[b])), 4) for b in model.B}
    congested = [lid for lid in model.L if abs(flows[lid]) >= 0.99 * float(l_map[lid].limit_mw)]
    lmps = {
        b: round(float(model.dual[model.balance[b]]), 2)
        for b in model.B
        if model.balance[b] in model.dual
    }
    load_shed = sum(float(pyo.value(model.shed[b])) for b in model.B)
    gen_cost = float(pyo.value(gen_cost_expr))
    tot_cost = float(pyo.value(model.obj))

    rent = sum(
        float(pyo.value(model.f[lid]))
        * (lmps.get(str(l_map[lid].to_bus), 0.0) - lmps.get(str(l_map[lid].from_bus), 0.0))
        for lid in model.L
    )
    spread = (max(lmps.values()) - min(lmps.values())) if lmps else 0.0

    return DCOPFResult(
        status=meta.termination,
        total_cost_dollar_h=round(tot_cost, 2),
        gen_cost_dollar_h=round(gen_cost, 2),
        load_shed_mw=round(load_shed, 2),
        congestion_rent_dollar_h=round(rent, 2),
        lmp_spread_dollar_mwh=round(spread, 2),
        dispatch_mw=dispatch,
        line_flows_mw=flows,
        line_loading_pct=loading,
        bus_angles_rad=angles,
        congested_lines=congested,
        bus_lmps_dollar_mwh=lmps,
    )


def analyze_congestion_and_n1_dc_opf(
    buses_df: pd.DataFrame,
    lines_df: pd.DataFrame,
    generators_df: pd.DataFrame,
    sweep_line_id: str | None = None,
    limit_multipliers: tuple[float, ...] = (0.75, 0.90, 1.00, 1.15, 1.35, 1.60),
    base_mva: float = 100.0,
    voll_dollar_mwh: float = 10_000.0,
    solver_cfg: SolverConfig | None = None,
) -> DCOPFCongestionAnalysis:
    """Compare unconstrained ED vs. DC-OPF, run N-1 line outage screening, and sweep limits."""
    total_load = float(buses_df["load_mw"].sum())
    ed = solve_economic_dispatch(generators_df, total_load, solver_cfg=solver_cfg)
    base = solve_dc_opf(
        buses_df,
        lines_df,
        generators_df,
        base_mva=base_mva,
        voll_dollar_mwh=voll_dollar_mwh,
        solver_cfg=solver_cfg,
    )

    active_ids = lines_df.loc[
        lines_df["status"].str.lower() == "in_service", "line_id"
    ].astype(str).tolist()
    n1_items: list[N1OutageItem] = []
    for lid in active_ids:
        mod_lines = lines_df.copy()
        mod_lines.loc[mod_lines["line_id"].astype(str) == lid, "status"] = "out_of_service"
        res = solve_dc_opf(
            buses_df,
            mod_lines,
            generators_df,
            base_mva=base_mva,
            voll_dollar_mwh=voll_dollar_mwh,
            solver_cfg=solver_cfg,
        )
        max_lmp = max(res.bus_lmps_dollar_mwh.values()) if res.bus_lmps_dollar_mwh else 0.0
        n1_items.append(
            N1OutageItem(
                outaged_line_id=lid,
                status=res.status,
                total_cost_dollar_h=res.total_cost_dollar_h,
                load_shed_mw=res.load_shed_mw,
                max_lmp_dollar_mwh=round(max_lmp, 2),
                congested_lines=res.congested_lines,
            )
        )

    target_line = sweep_line_id or (
        base.congested_lines[0] if base.congested_lines else active_ids[0]
    )
    base_limit = float(
        lines_df.loc[lines_df["line_id"].astype(str) == target_line, "limit_mw"].iloc[0]
    )
    sweep_pts: list[CorridorSweepPoint] = []
    for mult in limit_multipliers:
        lim = round(base_limit * mult, 1)
        mod_lines = lines_df.copy()
        mod_lines.loc[mod_lines["line_id"].astype(str) == target_line, "limit_mw"] = lim
        res = solve_dc_opf(
            buses_df,
            mod_lines,
            generators_df,
            base_mva=base_mva,
            voll_dollar_mwh=voll_dollar_mwh,
            solver_cfg=solver_cfg,
        )
        sweep_pts.append(
            CorridorSweepPoint(
                line_id=target_line,
                limit_mw=lim,
                total_cost_dollar_h=res.total_cost_dollar_h,
                lmp_spread_dollar_mwh=res.lmp_spread_dollar_mwh,
                congestion_rent_dollar_h=res.congestion_rent_dollar_h,
                congested=target_line in res.congested_lines,
            )
        )

    return DCOPFCongestionAnalysis(
        unconstrained_ed_cost_dollar_h=ed.total_cost_dollar_h,
        dc_opf_cost_dollar_h=base.total_cost_dollar_h,
        redispatch_cost_dollar_h=round(base.total_cost_dollar_h - ed.total_cost_dollar_h, 2),
        base_result=base,
        n1_screen=n1_items,
        corridor_sweep=sweep_pts,
    )
