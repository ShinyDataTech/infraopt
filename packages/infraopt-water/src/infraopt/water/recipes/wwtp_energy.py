"""Recipe 3.9: Wastewater treatment plant aeration, biogas CHP, and dewatering LP."""

import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, solve_pyomo_model


class WWTPEnergyResult(BaseModel):
    status: str
    grid_cost_nzd: float
    total_grid_kwh: float
    total_chp_kwh: float
    chp_dispatch_kw: list[float]
    grid_import_kw: list[float]
    biogas_storage_m3: list[float]
    dewatering_schedule: list[float]


def solve_wwtp_energy_dispatch(
    tariff_nzd_kwh: list[float],
    oxygen_req_kg_h: list[float],
    base_load_kw: list[float],
    biogas_prod_m3_h: list[float],
    kwh_per_kg_o2: float = 0.55,
    dewater_power_kw: float = 120.0,
    dewater_hours_req: float = 8.0,
    chp_max_kw: float = 250.0,
    chp_var_cost_nzd_kwh: float = 0.02,
    m3_biogas_per_kwh: float = 0.48,
    biogas_init_m3: float = 500.0,
    biogas_min_m3: float = 100.0,
    biogas_max_m3: float = 1200.0,
    solver_cfg: SolverConfig | None = None,
) -> WWTPEnergyResult:
    """Co-optimize WWTP aeration, biogas CHP generation, and flexible dewatering loads."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    T = len(tariff_nzd_kwh)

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
            tariff_nzd_kwh[t] * model.p_grid[t]
            + chp_var_cost_nzd_kwh * model.p_chp[t]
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
            grid_cost_nzd=0.0,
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
    grid_cost = sum(tariff_nzd_kwh[t] * grid_kw[t] for t in range(T))

    return WWTPEnergyResult(
        status=meta.termination,
        grid_cost_nzd=round(grid_cost, 2),
        total_grid_kwh=round(sum(grid_kw), 1),
        total_chp_kwh=round(sum(chp_kw), 1),
        chp_dispatch_kw=chp_kw,
        grid_import_kw=grid_kw,
        biogas_storage_m3=gas_m3,
        dewatering_schedule=dew,
    )
