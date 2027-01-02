"""Recipes 4.8 & 4.8b: Renewable capacity expansion LP & decarbonization abatement frontier."""

import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class CapacityExpansionResult(BaseModel):
    status: str
    solar_mw: float
    wind_mw: float
    bess_mwh: float
    firm_mw: float
    total_annual_cost_dollar: float
    annual_capex_dollar: float
    annual_opex_dollar: float
    carbon_intensity_kg_mwh: float
    total_co2_t_yr: float
    renewable_share_pct: float
    curtailment_pct: float
    dispatch_pv_mw: list[float]
    dispatch_wind_mw: list[float]
    dispatch_firm_mw: list[float]
    dispatch_bess_net_mw: list[float]
    soc_mwh: list[float]


class DecarbonizationFrontierPoint(BaseModel):
    max_carbon_intensity_kg_mwh: float
    status: str
    solar_mw: float
    wind_mw: float
    bess_mwh: float
    firm_mw: float
    total_annual_cost_dollar: float
    total_co2_t_yr: float
    renewable_share_pct: float
    curtailment_pct: float
    marginal_abatement_cost_dollar_tco2: float | None


def solve_renewable_capacity_expansion(
    demand_mw: list[float],
    solar_cf: list[float],
    wind_cf: list[float],
    hour_weight: float = 365.0,
    capex_solar_dollar_mw_yr: float = 110_000.0,
    capex_wind_dollar_mw_yr: float = 165_000.0,
    capex_bess_dollar_mwh_yr: float = 85_000.0,
    capex_firm_dollar_mw_yr: float = 120_000.0,
    opex_firm_dollar_mwh: float = 140.0,
    firm_emission_kg_mwh: float = 420.0,
    max_carbon_intensity_kg_mwh: float = 80.0,
    bess_duration_h: float = 4.0,
    eta_rt_sqrt: float = 0.92,
    solver_cfg: SolverConfig | None = None,
) -> CapacityExpansionResult:
    """Jointly size solar PV, wind, 4h BESS, and firm backup under a CO2-intensity cap."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    T = len(demand_mw)

    model = pyo.ConcreteModel()
    model.T = pyo.RangeSet(0, T - 1)
    model.T_soc = pyo.RangeSet(0, T)

    model.k_pv = pyo.Var(domain=pyo.NonNegativeReals)
    model.k_wind = pyo.Var(domain=pyo.NonNegativeReals)
    model.k_bess = pyo.Var(domain=pyo.NonNegativeReals)
    model.k_firm = pyo.Var(domain=pyo.NonNegativeReals)

    model.p_pv = pyo.Var(model.T, domain=pyo.NonNegativeReals)
    model.p_wind = pyo.Var(model.T, domain=pyo.NonNegativeReals)
    model.p_firm = pyo.Var(model.T, domain=pyo.NonNegativeReals)
    model.p_ch = pyo.Var(model.T, domain=pyo.NonNegativeReals)
    model.p_dis = pyo.Var(model.T, domain=pyo.NonNegativeReals)
    model.soc = pyo.Var(model.T_soc, domain=pyo.NonNegativeReals)

    capex_expr = (
        capex_solar_dollar_mw_yr * model.k_pv
        + capex_wind_dollar_mw_yr * model.k_wind
        + capex_bess_dollar_mwh_yr * model.k_bess
        + capex_firm_dollar_mw_yr * model.k_firm
    )
    opex_expr = sum(hour_weight * opex_firm_dollar_mwh * model.p_firm[t] for t in model.T)
    model.obj = pyo.Objective(expr=capex_expr + opex_expr, sense=pyo.minimize)

    model.balance = pyo.Constraint(
        model.T,
        rule=lambda m, t: m.p_pv[t] + m.p_wind[t] + m.p_firm[t] + m.p_dis[t] - m.p_ch[t]
        >= demand_mw[t],
    )
    model.pv_lim = pyo.Constraint(model.T, rule=lambda m, t: m.p_pv[t] <= solar_cf[t] * m.k_pv)
    model.wind_lim = pyo.Constraint(
        model.T, rule=lambda m, t: m.p_wind[t] <= wind_cf[t] * m.k_wind
    )
    model.firm_lim = pyo.Constraint(model.T, rule=lambda m, t: m.p_firm[t] <= m.k_firm)
    model.soc_cap = pyo.Constraint(model.T_soc, rule=lambda m, t: m.soc[t] <= m.k_bess)
    model.ch_lim = pyo.Constraint(
        model.T, rule=lambda m, t: m.p_ch[t] <= m.k_bess / bess_duration_h
    )
    model.dis_lim = pyo.Constraint(
        model.T, rule=lambda m, t: m.p_dis[t] <= m.k_bess / bess_duration_h
    )
    model.soc_cyc = pyo.Constraint(expr=model.soc[0] == model.soc[T])
    model.soc_dyn = pyo.Constraint(
        model.T,
        rule=lambda m, t: m.soc[t + 1]
        == m.soc[t] + eta_rt_sqrt * m.p_ch[t] - m.p_dis[t] / eta_rt_sqrt,
    )

    total_demand_mwh = sum(hour_weight * d for d in demand_mw)
    model.co2_cap = pyo.Constraint(
        expr=sum(hour_weight * firm_emission_kg_mwh * model.p_firm[t] for t in model.T)
        <= max_carbon_intensity_kg_mwh * total_demand_mwh
    )

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return CapacityExpansionResult(
            status=meta.termination,
            solar_mw=0.0,
            wind_mw=0.0,
            bess_mwh=0.0,
            firm_mw=0.0,
            total_annual_cost_dollar=0.0,
            annual_capex_dollar=0.0,
            annual_opex_dollar=0.0,
            carbon_intensity_kg_mwh=0.0,
            total_co2_t_yr=0.0,
            renewable_share_pct=0.0,
            curtailment_pct=0.0,
            dispatch_pv_mw=[],
            dispatch_wind_mw=[],
            dispatch_firm_mw=[],
            dispatch_bess_net_mw=[],
            soc_mwh=[],
        )

    k_pv = float(pyo.value(model.k_pv))
    k_wind = float(pyo.value(model.k_wind))
    capex_val = float(pyo.value(capex_expr))
    opex_val = float(pyo.value(opex_expr))
    d_pv = [round(float(pyo.value(model.p_pv[t])), 2) for t in model.T]
    d_wind = [round(float(pyo.value(model.p_wind[t])), 2) for t in model.T]
    d_firm = [round(float(pyo.value(model.p_firm[t])), 2) for t in model.T]
    d_bnet = [
        round(float(pyo.value(model.p_dis[t])) - float(pyo.value(model.p_ch[t])), 2)
        for t in model.T
    ]
    soc_l = [round(float(pyo.value(model.soc[t])), 2) for t in model.T_soc]

    firm_mwh = sum(hour_weight * x for x in d_firm)
    total_co2_t = (firm_mwh * firm_emission_kg_mwh) / 1000.0
    co2_int = (firm_mwh * firm_emission_kg_mwh) / total_demand_mwh if total_demand_mwh > 0 else 0.0
    ren_pct = max(0.0, (1.0 - firm_mwh / total_demand_mwh) * 100.0) if total_demand_mwh > 0 else 0.0

    avail_ren = sum(hour_weight * (solar_cf[t] * k_pv + wind_cf[t] * k_wind) for t in range(T))
    used_ren = sum(hour_weight * (d_pv[t] + d_wind[t]) for t in range(T))
    curt_pct = max(0.0, (avail_ren - used_ren) / avail_ren * 100.0) if avail_ren > 1e-6 else 0.0

    return CapacityExpansionResult(
        status=meta.termination,
        solar_mw=round(k_pv, 2),
        wind_mw=round(k_wind, 2),
        bess_mwh=round(float(pyo.value(model.k_bess)), 2),
        firm_mw=round(float(pyo.value(model.k_firm)), 2),
        total_annual_cost_dollar=round(capex_val + opex_val, 2),
        annual_capex_dollar=round(capex_val, 2),
        annual_opex_dollar=round(opex_val, 2),
        carbon_intensity_kg_mwh=round(co2_int, 1),
        total_co2_t_yr=round(total_co2_t, 1),
        renewable_share_pct=round(ren_pct, 1),
        curtailment_pct=round(curt_pct, 1),
        dispatch_pv_mw=d_pv,
        dispatch_wind_mw=d_wind,
        dispatch_firm_mw=d_firm,
        dispatch_bess_net_mw=d_bnet,
        soc_mwh=soc_l,
    )


def sweep_decarbonization_frontier(
    demand_mw: list[float],
    solar_cf: list[float],
    wind_cf: list[float],
    carbon_caps_kg_mwh: tuple[float, ...] = (250.0, 150.0, 100.0, 80.0, 50.0, 25.0, 10.0, 0.0),
    hour_weight: float = 365.0,
    solver_cfg: SolverConfig | None = None,
    **kwargs,
) -> list[DecarbonizationFrontierPoint]:
    """Sweep CO2-intensity caps and compute incremental marginal abatement cost ($/tCO2)."""
    pts: list[DecarbonizationFrontierPoint] = []
    prev_cost: float | None = None
    prev_co2: float | None = None
    for cap in sorted(carbon_caps_kg_mwh, reverse=True):
        r = solve_renewable_capacity_expansion(
            demand_mw,
            solar_cf,
            wind_cf,
            hour_weight=hour_weight,
            max_carbon_intensity_kg_mwh=float(cap),
            solver_cfg=solver_cfg,
            **kwargs,
        )
        mac = None
        if prev_cost is not None and prev_co2 is not None and (prev_co2 - r.total_co2_t_yr) > 1.0:
            mac = round((r.total_annual_cost_dollar - prev_cost) / (prev_co2 - r.total_co2_t_yr), 2)
        prev_cost = r.total_annual_cost_dollar
        prev_co2 = r.total_co2_t_yr
        pts.append(
            DecarbonizationFrontierPoint(
                max_carbon_intensity_kg_mwh=round(float(cap), 1),
                status=r.status,
                solar_mw=r.solar_mw,
                wind_mw=r.wind_mw,
                bess_mwh=r.bess_mwh,
                firm_mw=r.firm_mw,
                total_annual_cost_dollar=r.total_annual_cost_dollar,
                total_co2_t_yr=r.total_co2_t_yr,
                renewable_share_pct=r.renewable_share_pct,
                curtailment_pct=r.curtailment_pct,
                marginal_abatement_cost_dollar_tco2=mac,
            )
        )
    return pts
