"""Recipes 4.5 & 4.5b: BESS arbitrage, degradation cost, peak-demand shaving & sizing sweeps."""

import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class BESSDispatchResult(BaseModel):
    status: str
    baseline_cost_dollar: float
    energy_cost_dollar: float
    demand_charge_dollar: float
    degradation_cost_dollar: float
    total_cost_dollar: float
    net_savings_dollar: float
    peak_import_mw: float
    baseline_peak_mw: float
    throughput_mwh: float
    equivalent_cycles: float
    charge_mw: list[float]
    discharge_mw: list[float]
    soc_mwh: list[float]


class BESSDegradationPoint(BaseModel):
    deg_cost_dollar_mwh: float
    total_cost_dollar: float
    net_savings_dollar: float
    throughput_mwh: float
    equivalent_cycles: float
    peak_import_mw: float


class BESSSizePoint(BaseModel):
    capacity_mwh: float
    p_max_mw: float
    total_cost_dollar: float
    net_savings_dollar: float
    peak_import_mw: float
    equivalent_cycles: float


class BESSSweepReport(BaseModel):
    baseline_cost_dollar: float
    degradation_frontier: list[BESSDegradationPoint]
    sizing_frontier: list[BESSSizePoint]


def solve_bess_arbitrage(
    price_dollar_mwh: list[float],
    site_load_mw: list[float],
    e_min_mwh: float = 2.0,
    e_max_mwh: float = 20.0,
    e_init_mwh: float = 10.0,
    p_max_mw: float = 5.0,
    eta_c: float = 0.95,
    eta_d: float = 0.95,
    deg_cost_dollar_mwh: float = 8.0,
    demand_charge_dollar_mw_day: float = 250.0,
    dt_h: float = 1.0,
    solver_cfg: SolverConfig | None = None,
) -> BESSDispatchResult:
    """Co-optimize BESS arbitrage, throughput degradation, and peak-demand shaving."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    T = len(price_dollar_mwh)
    deg = max(1e-3, float(deg_cost_dollar_mwh))

    base_energy = sum(price_dollar_mwh[t] * site_load_mw[t] * dt_h for t in range(T))
    base_peak = max(site_load_mw) if site_load_mw else 0.0
    base_total = base_energy + demand_charge_dollar_mw_day * base_peak

    model = pyo.ConcreteModel()
    model.T = pyo.RangeSet(0, T - 1)
    model.T_soc = pyo.RangeSet(0, T)
    model.p_ch = pyo.Var(model.T, bounds=(0.0, p_max_mw))
    model.p_dis = pyo.Var(model.T, bounds=(0.0, p_max_mw))
    model.soc = pyo.Var(model.T_soc, bounds=(e_min_mwh, e_max_mwh))
    model.p_peak = pyo.Var(domain=pyo.NonNegativeReals)

    model.obj = pyo.Objective(
        expr=sum(
            (
                price_dollar_mwh[t] * (site_load_mw[t] + model.p_ch[t] - model.p_dis[t])
                + deg * (model.p_ch[t] + model.p_dis[t])
            )
            * dt_h
            for t in model.T
        )
        + demand_charge_dollar_mw_day * model.p_peak,
        sense=pyo.minimize,
    )
    model.soc_init = pyo.Constraint(expr=model.soc[0] == e_init_mwh)
    model.soc_end = pyo.Constraint(expr=model.soc[T] >= e_init_mwh)
    model.soc_dyn = pyo.Constraint(
        model.T,
        rule=lambda m, t: m.soc[t + 1] == m.soc[t] + dt_h * (eta_c * m.p_ch[t] - m.p_dis[t] / eta_d),
    )
    model.peak_link = pyo.Constraint(
        model.T, rule=lambda m, t: m.p_peak >= site_load_mw[t] + m.p_ch[t] - m.p_dis[t]
    )

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return BESSDispatchResult(
            status=meta.termination,
            baseline_cost_dollar=round(base_total, 2),
            energy_cost_dollar=0.0,
            demand_charge_dollar=0.0,
            degradation_cost_dollar=0.0,
            total_cost_dollar=0.0,
            net_savings_dollar=0.0,
            peak_import_mw=0.0,
            baseline_peak_mw=round(base_peak, 3),
            throughput_mwh=0.0,
            equivalent_cycles=0.0,
            charge_mw=[],
            discharge_mw=[],
            soc_mwh=[],
        )

    ch = [round(float(pyo.value(model.p_ch[t])), 3) for t in model.T]
    dis = [round(float(pyo.value(model.p_dis[t])), 3) for t in model.T]
    soc = [round(float(pyo.value(model.soc[t])), 3) for t in model.T_soc]
    peak_mw = float(pyo.value(model.p_peak))
    e_cost = sum(price_dollar_mwh[t] * (site_load_mw[t] + ch[t] - dis[t]) * dt_h for t in range(T))
    d_cost = demand_charge_dollar_mw_day * peak_mw
    w_cost = sum(deg * (ch[t] + dis[t]) * dt_h for t in range(T))
    tot = e_cost + d_cost + w_cost
    throughput = sum((ch[t] + dis[t]) * dt_h for t in range(T))
    cycles = throughput / (2.0 * e_max_mwh) if e_max_mwh > 0 else 0.0

    return BESSDispatchResult(
        status=meta.termination,
        baseline_cost_dollar=round(base_total, 2),
        energy_cost_dollar=round(e_cost, 2),
        demand_charge_dollar=round(d_cost, 2),
        degradation_cost_dollar=round(w_cost, 2),
        total_cost_dollar=round(tot, 2),
        net_savings_dollar=round(base_total - tot, 2),
        peak_import_mw=round(peak_mw, 3),
        baseline_peak_mw=round(base_peak, 3),
        throughput_mwh=round(throughput, 2),
        equivalent_cycles=round(cycles, 2),
        charge_mw=ch,
        discharge_mw=dis,
        soc_mwh=soc,
    )


def sweep_bess_degradation_and_size(
    price_dollar_mwh: list[float],
    site_load_mw: list[float],
    deg_costs_dollar_mwh: tuple[float, ...] = (0.0, 4.0, 8.0, 15.0, 25.0, 40.0),
    capacities_mwh: tuple[float, ...] = (10.0, 20.0, 30.0, 40.0),
    c_rate: float = 0.25,
    demand_charge_dollar_mw_day: float = 250.0,
    solver_cfg: SolverConfig | None = None,
) -> BESSSweepReport:
    """Sweep BESS wear cost and energy capacity to map cycling and sizing frontiers."""
    deg_pts: list[BESSDegradationPoint] = []
    base_cost = 0.0
    for dc in deg_costs_dollar_mwh:
        r = solve_bess_arbitrage(
            price_dollar_mwh,
            site_load_mw,
            deg_cost_dollar_mwh=float(dc),
            demand_charge_dollar_mw_day=demand_charge_dollar_mw_day,
            solver_cfg=solver_cfg,
        )
        base_cost = r.baseline_cost_dollar
        deg_pts.append(
            BESSDegradationPoint(
                deg_cost_dollar_mwh=round(float(dc), 2),
                total_cost_dollar=r.total_cost_dollar,
                net_savings_dollar=r.net_savings_dollar,
                throughput_mwh=r.throughput_mwh,
                equivalent_cycles=r.equivalent_cycles,
                peak_import_mw=r.peak_import_mw,
            )
        )

    size_pts: list[BESSSizePoint] = []
    for cap in capacities_mwh:
        pmax = float(cap) * c_rate
        r = solve_bess_arbitrage(
            price_dollar_mwh,
            site_load_mw,
            e_min_mwh=0.10 * float(cap),
            e_max_mwh=float(cap),
            e_init_mwh=0.50 * float(cap),
            p_max_mw=pmax,
            deg_cost_dollar_mwh=8.0,
            demand_charge_dollar_mw_day=demand_charge_dollar_mw_day,
            solver_cfg=solver_cfg,
        )
        size_pts.append(
            BESSSizePoint(
                capacity_mwh=round(float(cap), 1),
                p_max_mw=round(pmax, 2),
                total_cost_dollar=r.total_cost_dollar,
                net_savings_dollar=r.net_savings_dollar,
                peak_import_mw=r.peak_import_mw,
                equivalent_cycles=r.equivalent_cycles,
            )
        )

    return BESSSweepReport(
        baseline_cost_dollar=round(base_cost, 2),
        degradation_frontier=deg_pts,
        sizing_frontier=size_pts,
    )
