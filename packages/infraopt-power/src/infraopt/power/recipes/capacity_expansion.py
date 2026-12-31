"""Recipe 4.8: Least-cost solar/wind/BESS/firm capacity expansion LP."""

import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class CapacityExpansionResult(BaseModel):
    status: str
    solar_mw: float
    wind_mw: float
    bess_mwh: float
    firm_mw: float
    total_annual_cost_nzd: float
    annual_capex_nzd: float
    annual_opex_nzd: float
    carbon_intensity_kg_mwh: float
    renewable_share_pct: float


def solve_renewable_capacity_expansion(
    demand_mw: list[float],
    solar_cf: list[float],
    wind_cf: list[float],
    hour_weight: float = 365.0,
    capex_solar_nzd_mw_yr: float = 110_000.0,
    capex_wind_nzd_mw_yr: float = 165_000.0,
    capex_bess_nzd_mwh_yr: float = 85_000.0,
    capex_firm_nzd_mw_yr: float = 120_000.0,
    opex_firm_nzd_mwh: float = 140.0,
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
        capex_solar_nzd_mw_yr * model.k_pv
        + capex_wind_nzd_mw_yr * model.k_wind
        + capex_bess_nzd_mwh_yr * model.k_bess
        + capex_firm_nzd_mw_yr * model.k_firm
    )
    opex_expr = sum(hour_weight * opex_firm_nzd_mwh * model.p_firm[t] for t in model.T)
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
            total_annual_cost_nzd=0.0,
            annual_capex_nzd=0.0,
            annual_opex_nzd=0.0,
            carbon_intensity_kg_mwh=0.0,
            renewable_share_pct=0.0,
        )

    capex_val = float(pyo.value(capex_expr))
    opex_val = float(pyo.value(opex_expr))
    firm_mwh = sum(hour_weight * float(pyo.value(model.p_firm[t])) for t in model.T)
    co2_int = (firm_mwh * firm_emission_kg_mwh) / total_demand_mwh if total_demand_mwh > 0 else 0.0
    ren_pct = max(0.0, (1.0 - firm_mwh / total_demand_mwh) * 100.0) if total_demand_mwh > 0 else 0.0

    return CapacityExpansionResult(
        status=meta.termination,
        solar_mw=round(float(pyo.value(model.k_pv)), 2),
        wind_mw=round(float(pyo.value(model.k_wind)), 2),
        bess_mwh=round(float(pyo.value(model.k_bess)), 2),
        firm_mw=round(float(pyo.value(model.k_firm)), 2),
        total_annual_cost_nzd=round(capex_val + opex_val, 2),
        annual_capex_nzd=round(capex_val, 2),
        annual_opex_nzd=round(opex_val, 2),
        carbon_intensity_kg_mwh=round(co2_int, 1),
        renewable_share_pct=round(ren_pct, 1),
    )
