"""Recipe 3.9: Wastewater treatment plant aeration, biogas CHP, and dewatering LP."""

import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class WWTPEnergyResult(BaseModel):
    status: str
    grid_cost_dollar: float
    total_grid_kwh: float
    total_chp_kwh: float
    chp_dispatch_kw: list[float]
    grid_import_kw: list[float]
    biogas_storage_m3: list[float]
    dewatering_schedule: list[float]


class BiogasStorageSweepPoint(BaseModel):
    biogas_max_m3: float
    status: str
    grid_cost_dollar: float
    total_chp_kwh: float
    peak_grid_kw: float


class WWTPBiogasComparison(BaseModel):
    with_chp: WWTPEnergyResult
    grid_only_cost_dollar: float
    grid_only_peak_kw: float
    daily_savings_dollar: float
    annual_savings_dollar: float
    co2_avoided_kg_day: float
    storage_sweep: list[BiogasStorageSweepPoint]


def solve_wwtp_energy_dispatch(
    tariff_dollar_kwh: list[float],
    oxygen_req_kg_h: list[float],
    base_load_kw: list[float],
    biogas_prod_m3_h: list[float],
    kwh_per_kg_o2: float = 0.55,
    dewater_power_kw: float = 120.0,
    dewater_hours_req: float = 8.0,
    chp_max_kw: float = 250.0,
    chp_var_cost_dollar_kwh: float = 0.02,
    m3_biogas_per_kwh: float = 0.48,
    biogas_init_m3: float = 500.0,
    biogas_min_m3: float = 100.0,
    biogas_max_m3: float = 1200.0,
    solver_cfg: SolverConfig | None = None,
) -> WWTPEnergyResult:
    """Co-optimize WWTP aeration, biogas CHP generation, and flexible dewatering loads."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    T = len(tariff_dollar_kwh)

    model = pyo.ConcreteModel()
    model.T = pyo.RangeSet(0, T - 1)
    model.T_gas = pyo.RangeSet(0, T)

    model.p_grid = pyo.Var(model.T, domain=pyo.NonNegativeReals)
    model.p_chp = pyo.Var(model.T, bounds=(0.0, chp_max_kw))
    model.o2 = pyo.Var(model.T, domain=pyo.NonNegativeReals)
    model.dewater = pyo.Var(model.T, bounds=(0.0, 1.0))
    model.gas = pyo.Var(model.T_gas, bounds=(biogas_min_m3, biogas_max_m3))
    model.flare = pyo.Var(model.T, domain=pyo.NonNegativeReals)

    model.obj = pyo.Objective(
        expr=sum(
            tariff_dollar_kwh[t] * model.p_grid[t]
            + chp_var_cost_dollar_kwh * model.p_chp[t]
            + 0.001 * model.flare[t]
            for t in model.T
        ),
        sense=pyo.minimize,
    )
    model.power_bal = pyo.Constraint(
        model.T,
        rule=lambda m, t: m.p_grid[t] + m.p_chp[t]
        >= base_load_kw[t] + kwh_per_kg_o2 * m.o2[t] + dewater_power_kw * m.dewater[t],
    )
    model.o2_floor = pyo.Constraint(model.T, rule=lambda m, t: m.o2[t] >= oxygen_req_kg_h[t])
    model.dewater_req = pyo.Constraint(
        expr=sum(model.dewater[t] for t in model.T) >= dewater_hours_req
    )
    model.gas_init = pyo.Constraint(expr=model.gas[0] == biogas_init_m3)
    model.gas_end = pyo.Constraint(expr=model.gas[T] >= biogas_init_m3)
    model.gas_bal = pyo.Constraint(
        model.T,
        rule=lambda m, t: m.gas[t + 1]
        == m.gas[t] + biogas_prod_m3_h[t] - m3_biogas_per_kwh * m.p_chp[t] - m.flare[t],
    )

    meta = solve_pyomo_model(model, cfg)
    if meta.termination.lower() != "optimal":
        return WWTPEnergyResult(
            status=meta.termination,
            grid_cost_dollar=0.0,
            total_grid_kwh=0.0,
            total_chp_kwh=0.0,
            chp_dispatch_kw=[],
            grid_import_kw=[],
            biogas_storage_m3=[],
            dewatering_schedule=[],
        )

    grid_kw = [round(float(pyo.value(model.p_grid[t])), 2) for t in model.T]
    chp_kw = [round(float(pyo.value(model.p_chp[t])), 2) for t in model.T]
    gas_m3 = [round(float(pyo.value(model.gas[t])), 1) for t in model.T_gas]
    dew = [round(float(pyo.value(model.dewater[t])), 2) for t in model.T]
    grid_cost = sum(tariff_dollar_kwh[t] * grid_kw[t] for t in range(T))

    return WWTPEnergyResult(
        status=meta.termination,
        grid_cost_dollar=round(grid_cost, 2),
        total_grid_kwh=round(sum(grid_kw), 1),
        total_chp_kwh=round(sum(chp_kw), 1),
        chp_dispatch_kw=chp_kw,
        grid_import_kw=grid_kw,
        biogas_storage_m3=gas_m3,
        dewatering_schedule=dew,
    )


def compare_wwtp_with_and_without_chp(
    tariff_dollar_kwh: list[float],
    oxygen_req_kg_h: list[float],
    base_load_kw: list[float],
    biogas_prod_m3_h: list[float],
    dewater_hours_req: float = 8.0,
    chp_max_kw: float = 250.0,
    grid_co2_kg_per_kwh: float = 0.28,
    storage_sizes_m3: tuple[float, ...] = (600.0, 900.0, 1200.0, 1600.0, 2200.0),
    solver_cfg: SolverConfig | None = None,
) -> WWTPBiogasComparison:
    """Compare grid-only WWTP vs. biogas CHP + flexible dewatering and sweep gas holder size."""
    no_chp = solve_wwtp_energy_dispatch(
        tariff_dollar_kwh, oxygen_req_kg_h, base_load_kw, biogas_prod_m3_h,
        dewater_hours_req=dewater_hours_req, chp_max_kw=0.0, solver_cfg=solver_cfg,
    )
    with_chp = solve_wwtp_energy_dispatch(
        tariff_dollar_kwh, oxygen_req_kg_h, base_load_kw, biogas_prod_m3_h,
        dewater_hours_req=dewater_hours_req, chp_max_kw=chp_max_kw, solver_cfg=solver_cfg,
    )
    sweep: list[BiogasStorageSweepPoint] = []
    for sz in storage_sizes_m3:
        r = solve_wwtp_energy_dispatch(
            tariff_dollar_kwh, oxygen_req_kg_h, base_load_kw, biogas_prod_m3_h,
            dewater_hours_req=dewater_hours_req, chp_max_kw=chp_max_kw,
            biogas_max_m3=float(sz), solver_cfg=solver_cfg,
        )
        sweep.append(
            BiogasStorageSweepPoint(
                biogas_max_m3=float(sz),
                status=r.status,
                grid_cost_dollar=r.grid_cost_dollar,
                total_chp_kwh=r.total_chp_kwh,
                peak_grid_kw=round(max(r.grid_import_kw, default=0.0), 2),
            )
        )

    daily_save = no_chp.grid_cost_dollar - with_chp.grid_cost_dollar
    return WWTPBiogasComparison(
        with_chp=with_chp,
        grid_only_cost_dollar=no_chp.grid_cost_dollar,
        grid_only_peak_kw=round(max(no_chp.grid_import_kw, default=0.0), 2),
        daily_savings_dollar=round(daily_save, 2),
        annual_savings_dollar=round(daily_save * 365.0, 2),
        co2_avoided_kg_day=round(with_chp.total_chp_kwh * grid_co2_kg_per_kwh, 1),
        storage_sweep=sweep,
    )
