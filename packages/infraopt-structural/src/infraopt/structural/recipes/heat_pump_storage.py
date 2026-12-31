"""Recipe 5.9: Heat pump + hot-water buffer tank dispatch LP."""

import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class HeatPumpStorageResult(BaseModel):
    status: str
    energy_cost_nzd: float
    demand_charge_nzd: float
    total_cost_nzd: float
    peak_site_kw: float
    hp_elec_kw: list[float]
    tank_energy_kwh_th: list[float]


def solve_heat_pump_storage(
    thermal_load_kw: list[float],
    base_elec_load_kw: list[float],
    tariff_nzd_kwh: list[float],
    cop_profile: list[float],
    hp_max_elec_kw: float = 40.0,
    tank_min_kwh_th: float = 20.0,
    tank_max_kwh_th: float = 300.0,
    tank_init_kwh_th: float = 120.0,
    loss_frac_per_h: float = 0.015,
    demand_charge_nzd_kw_day: float = 0.55,
    dt_h: float = 1.0,
    solver_cfg: SolverConfig | None = None,
) -> HeatPumpStorageResult:
    """Co-optimize heat pump dispatch, hot-water buffer tank, ToU rates, and peak-demand ratchets."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    T = len(thermal_load_kw)

    model = pyo.ConcreteModel()
    model.T = pyo.RangeSet(0, T - 1)
    model.T_soc = pyo.RangeSet(0, T)
    model.p_hp = pyo.Var(model.T, bounds=(0.0, hp_max_elec_kw))
    model.e_tank = pyo.Var(model.T_soc, bounds=(tank_min_kwh_th, tank_max_kwh_th))
    model.p_peak = pyo.Var(domain=pyo.NonNegativeReals)

    model.obj = pyo.Objective(
        expr=sum(
            tariff_nzd_kwh[t] * (base_elec_load_kw[t] + model.p_hp[t]) * dt_h for t in model.T
        )
        + demand_charge_nzd_kw_day * model.p_peak,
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
            energy_cost_nzd=0.0,
            demand_charge_nzd=0.0,
            total_cost_nzd=0.0,
            peak_site_kw=0.0,
            hp_elec_kw=[],
            tank_energy_kwh_th=[],
        )

    hp_kw = [round(float(pyo.value(model.p_hp[t])), 2) for t in model.T]
    tank_e = [round(float(pyo.value(model.e_tank[t])), 1) for t in model.T_soc]
    peak_kw = float(pyo.value(model.p_peak))
    e_cost = sum(tariff_nzd_kwh[t] * (base_elec_load_kw[t] + hp_kw[t]) * dt_h for t in range(T))
    d_cost = demand_charge_nzd_kw_day * peak_kw

    return HeatPumpStorageResult(
        status=meta.termination,
        energy_cost_nzd=round(e_cost, 2),
        demand_charge_nzd=round(d_cost, 2),
        total_cost_nzd=round(e_cost + d_cost, 2),
        peak_site_kw=round(peak_kw, 2),
        hp_elec_kw=hp_kw,
        tank_energy_kwh_th=tank_e,
    )
