"""Recipes 5.9 & 5.9b: Heat pump + hot-water buffer tank LP plus sizing & demand sweeps."""

import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class HeatPumpStorageResult(BaseModel):
    status: str
    baseline_cost_dollar: float
    energy_cost_dollar: float
    demand_charge_dollar: float
    total_cost_dollar: float
    net_savings_dollar: float
    baseline_peak_kw: float
    peak_site_kw: float
    hp_elec_kw: list[float]
    tank_energy_kwh_th: list[float]


class TankSizeSweepPoint(BaseModel):
    tank_max_kwh_th: float
    total_cost_dollar: float
    net_savings_dollar: float
    peak_site_kw: float


class DemandChargeSweepPoint(BaseModel):
    demand_charge_dollar_kw_day: float
    total_cost_dollar: float
    peak_site_kw: float


class HeatPumpSweepReport(BaseModel):
    baseline_cost_dollar: float
    tank_sweep: list[TankSizeSweepPoint]
    demand_sweep: list[DemandChargeSweepPoint]


def solve_heat_pump_storage(
    thermal_load_kw: list[float],
    base_elec_load_kw: list[float],
    tariff_dollar_kwh: list[float],
    cop_profile: list[float],
    hp_max_elec_kw: float = 45.0,
    tank_min_kwh_th: float = 20.0,
    tank_max_kwh_th: float = 350.0,
    tank_init_kwh_th: float = 120.0,
    loss_frac_per_h: float = 0.015,
    demand_charge_dollar_kw_day: float = 0.55,
    dt_h: float = 1.0,
    solver_cfg: SolverConfig | None = None,
) -> HeatPumpStorageResult:
    """Co-optimize heat pump dispatch, hot-water buffer tank, ToU rates, and peak-demand ratchets."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    T = len(thermal_load_kw)

    # No-storage baseline: heat pump matches instantaneous thermal load
    base_hp = [thermal_load_kw[t] / max(cop_profile[t], 1e-3) for t in range(T)]
    base_site = [base_elec_load_kw[t] + base_hp[t] for t in range(T)]
    base_peak = max(base_site) if base_site else 0.0
    base_e_cost = sum(tariff_dollar_kwh[t] * base_site[t] * dt_h for t in range(T))
    base_tot = base_e_cost + demand_charge_dollar_kw_day * base_peak

    model = pyo.ConcreteModel()
    model.T = pyo.RangeSet(0, T - 1)
    model.T_soc = pyo.RangeSet(0, T)
    model.p_hp = pyo.Var(model.T, bounds=(0.0, hp_max_elec_kw))
    model.e_tank = pyo.Var(model.T_soc, bounds=(tank_min_kwh_th, tank_max_kwh_th))
    model.p_peak = pyo.Var(domain=pyo.NonNegativeReals)

    model.obj = pyo.Objective(
        expr=sum(
            tariff_dollar_kwh[t] * (base_elec_load_kw[t] + model.p_hp[t]) * dt_h for t in model.T
        )
        + demand_charge_dollar_kw_day * model.p_peak,
        sense=pyo.minimize,
    )
    model.e_init = pyo.Constraint(expr=model.e_tank[0] == tank_init_kwh_th)
    model.e_end = pyo.Constraint(expr=model.e_tank[T] >= tank_init_kwh_th)
    model.tank_dyn = pyo.Constraint(
        model.T,
        rule=lambda m, t: m.e_tank[t + 1]
        == (1.0 - loss_frac_per_h) * m.e_tank[t]
        + dt_h * (cop_profile[t] * m.p_hp[t] - thermal_load_kw[t]),
    )
    model.peak_link = pyo.Constraint(
        model.T, rule=lambda m, t: m.p_peak >= base_elec_load_kw[t] + m.p_hp[t]
    )

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return HeatPumpStorageResult(
            status=meta.termination,
            baseline_cost_dollar=round(base_tot, 2),
            energy_cost_dollar=0.0,
            demand_charge_dollar=0.0,
            total_cost_dollar=0.0,
            net_savings_dollar=0.0,
            baseline_peak_kw=round(base_peak, 2),
            peak_site_kw=0.0,
            hp_elec_kw=[],
            tank_energy_kwh_th=[],
        )

    hp_kw = [round(float(pyo.value(model.p_hp[t])), 2) for t in model.T]
    tank_e = [round(float(pyo.value(model.e_tank[t])), 1) for t in model.T_soc]
    peak_kw = float(pyo.value(model.p_peak))
    e_cost = sum(tariff_dollar_kwh[t] * (base_elec_load_kw[t] + hp_kw[t]) * dt_h for t in range(T))
    d_cost = demand_charge_dollar_kw_day * peak_kw
    tot = e_cost + d_cost

    return HeatPumpStorageResult(
        status=meta.termination,
        baseline_cost_dollar=round(base_tot, 2),
        energy_cost_dollar=round(e_cost, 2),
        demand_charge_dollar=round(d_cost, 2),
        total_cost_dollar=round(tot, 2),
        net_savings_dollar=round(base_tot - tot, 2),
        baseline_peak_kw=round(base_peak, 2),
        peak_site_kw=round(peak_kw, 2),
        hp_elec_kw=hp_kw,
        tank_energy_kwh_th=tank_e,
    )


def sweep_heat_pump_tank_and_demand_charge(
    thermal_load_kw: list[float],
    base_elec_load_kw: list[float],
    tariff_dollar_kwh: list[float],
    cop_profile: list[float],
    tank_sizes_kwh_th: tuple[float, ...] = (120.0, 200.0, 280.0, 350.0, 450.0, 600.0),
    demand_charges: tuple[float, ...] = (0.0, 0.25, 0.55, 0.90, 1.40),
    solver_cfg: SolverConfig | None = None,
) -> HeatPumpSweepReport:
    """Sweep hot-water tank capacity and demand-charge ratchet rates."""
    t_pts: list[TankSizeSweepPoint] = []
    base_cost = 0.0
    for cap in tank_sizes_kwh_th:
        r = solve_heat_pump_storage(
            thermal_load_kw, base_elec_load_kw, tariff_dollar_kwh, cop_profile,
            tank_min_kwh_th=20.0, tank_max_kwh_th=float(cap),
            tank_init_kwh_th=min(120.0, float(cap) * 0.5),
            solver_cfg=solver_cfg,
        )
        base_cost = r.baseline_cost_dollar
        t_pts.append(
            TankSizeSweepPoint(
                tank_max_kwh_th=round(float(cap), 1),
                total_cost_dollar=r.total_cost_dollar,
                net_savings_dollar=r.net_savings_dollar,
                peak_site_kw=r.peak_site_kw,
            )
        )

    d_pts: list[DemandChargeSweepPoint] = []
    for dc in demand_charges:
        r = solve_heat_pump_storage(
            thermal_load_kw, base_elec_load_kw, tariff_dollar_kwh, cop_profile,
            demand_charge_dollar_kw_day=float(dc), solver_cfg=solver_cfg,
        )
        d_pts.append(
            DemandChargeSweepPoint(
                demand_charge_dollar_kw_day=round(float(dc), 2),
                total_cost_dollar=r.total_cost_dollar,
                peak_site_kw=r.peak_site_kw,
            )
        )

    return HeatPumpSweepReport(
        baseline_cost_dollar=round(base_cost, 2), tank_sweep=t_pts, demand_sweep=d_pts
    )
