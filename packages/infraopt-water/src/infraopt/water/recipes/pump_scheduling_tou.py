"""Recipe 3.4: 24-hour fixed-speed pump scheduling under Time-of-Use tariffs MILP."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class PumpScheduleResult(BaseModel):
    status: str
    total_energy_cost_nzd: float
    total_startups: int
    total_kwh: float
    tank_volume_m3: list[float]
    pump_on_matrix: dict[str, list[int]]


def solve_fixed_pump_tou_schedule(
    pumps_df: pd.DataFrame,
    tariff_nzd_kwh: list[float],
    demand_m3h: list[float],
    v_init_m3: float,
    v_min_m3: float,
    v_max_m3: float,
    startup_cost_nzd: float = 15.0,
    solver_cfg: SolverConfig | None = None,
) -> PumpScheduleResult:
    """Optimize fixed-speed pump on/off schedule under Time-of-Use tariffs."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    T = len(tariff_nzd_kwh)
    pumps = pumps_df["pump_id"].astype(str).tolist()
    p_map = {str(r.pump_id): r for r in pumps_df.itertuples(index=False)}

    model = pyo.ConcreteModel()
    model.P = pyo.Set(initialize=pumps)
    model.T = pyo.RangeSet(0, T - 1)
    model.T_vol = pyo.RangeSet(0, T)

    model.u = pyo.Var(model.P, model.T, domain=pyo.Binary)
    model.s = pyo.Var(model.P, model.T, domain=pyo.Binary)
    model.V = pyo.Var(model.T_vol, bounds=(v_min_m3, v_max_m3))

    model.obj = pyo.Objective(
        expr=sum(
            tariff_nzd_kwh[t] * float(p_map[p].power_kw) * model.u[p, t]
            + startup_cost_nzd * model.s[p, t]
            for p in model.P
            for t in model.T
        ),
        sense=pyo.minimize,
    )
    model.v_init = pyo.Constraint(expr=model.V[0] == v_init_m3)
    model.v_end = pyo.Constraint(expr=model.V[T] >= v_init_m3)
    model.balance = pyo.Constraint(
        model.T,
        rule=lambda m, t: m.V[t + 1]
        == m.V[t] + sum(float(p_map[p].flow_m3h) * m.u[p, t] for p in m.P) - demand_m3h[t],
    )
    model.startup = pyo.Constraint(
        model.P,
        model.T,
        rule=lambda m, p, t: m.s[p, t] >= m.u[p, t] - (0 if t == 0 else m.u[p, t - 1]),
    )

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return PumpScheduleResult(
            status=meta.termination,
            total_energy_cost_nzd=0.0,
            total_startups=0,
            total_kwh=0.0,
            tank_volume_m3=[],
            pump_on_matrix={},
        )

    on_matrix = {p: [int(round(float(pyo.value(model.u[p, t])))) for t in model.T] for p in model.P}
    tank_vols = [round(float(pyo.value(model.V[t])), 1) for t in model.T_vol]
    total_kwh = sum(float(p_map[p].power_kw) * on_matrix[p][t] for p in model.P for t in model.T)
    total_cost = sum(
        tariff_nzd_kwh[t] * float(p_map[p].power_kw) * on_matrix[p][t]
        for p in model.P
        for t in model.T
    )
    total_starts = sum(
        int(round(float(pyo.value(model.s[p, t])))) for p in model.P for t in model.T
    )

    return PumpScheduleResult(
        status=meta.termination,
        total_energy_cost_nzd=round(total_cost, 2),
        total_startups=total_starts,
        total_kwh=round(total_kwh, 1),
        tank_volume_m3=tank_vols,
        pump_on_matrix=on_matrix,
    )
