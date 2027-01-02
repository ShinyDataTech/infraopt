"""Recipe 3.4: 24-hour fixed-speed pump scheduling under Time-of-Use tariffs MILP."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class PumpScheduleResult(BaseModel):
    status: str
    total_energy_cost_dollar: float
    total_startups: int
    total_kwh: float
    tank_volume_m3: list[float]
    pump_on_matrix: dict[str, list[int]]


class StartupPenaltyPoint(BaseModel):
    startup_cost_dollar: float
    status: str
    total_energy_cost_dollar: float
    total_startups: int
    total_kwh: float
    peak_hour_kwh: float


class PumpTariffComparisonResult(BaseModel):
    tou_result: PumpScheduleResult
    flat_baseline_cost_dollar: float
    flat_baseline_peak_kwh: float
    tou_peak_kwh: float
    daily_savings_dollar: float
    annual_savings_dollar: float
    savings_pct: float
    startup_sweep: list[StartupPenaltyPoint]


def solve_fixed_pump_tou_schedule(
    pumps_df: pd.DataFrame,
    tariff_dollar_kwh: list[float],
    demand_m3h: list[float],
    v_init_m3: float,
    v_min_m3: float,
    v_max_m3: float,
    startup_cost_dollar: float = 15.0,
    solver_cfg: SolverConfig | None = None,
) -> PumpScheduleResult:
    """Optimize fixed-speed pump on/off schedule under Time-of-Use tariffs."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    T = len(tariff_dollar_kwh)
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
            tariff_dollar_kwh[t] * float(p_map[p].power_kw) * model.u[p, t]
            + startup_cost_dollar * model.s[p, t]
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
            total_energy_cost_dollar=0.0,
            total_startups=0,
            total_kwh=0.0,
            tank_volume_m3=[],
            pump_on_matrix={},
        )

    on_matrix = {p: [int(round(float(pyo.value(model.u[p, t])))) for t in model.T] for p in model.P}
    tank_vols = [round(float(pyo.value(model.V[t])), 1) for t in model.T_vol]
    total_kwh = sum(float(p_map[p].power_kw) * on_matrix[p][t] for p in model.P for t in model.T)
    total_cost = sum(
        tariff_dollar_kwh[t] * float(p_map[p].power_kw) * on_matrix[p][t]
        for p in model.P
        for t in model.T
    )
    total_starts = sum(
        int(round(float(pyo.value(model.s[p, t])))) for p in model.P for t in model.T
    )

    return PumpScheduleResult(
        status=meta.termination,
        total_energy_cost_dollar=round(total_cost, 2),
        total_startups=total_starts,
        total_kwh=round(total_kwh, 1),
        tank_volume_m3=tank_vols,
        pump_on_matrix=on_matrix,
    )


def compare_flat_vs_tou_pumping(
    pumps_df: pd.DataFrame,
    tariff_dollar_kwh: list[float],
    demand_m3h: list[float],
    v_init_m3: float,
    v_min_m3: float,
    v_max_m3: float,
    startup_cost_dollar: float = 15.0,
    peak_tariff_threshold: float = 0.28,
    startup_penalties: tuple[float, ...] = (0.0, 15.0, 40.0, 80.0),
    solver_cfg: SolverConfig | None = None,
) -> PumpTariffComparisonResult:
    """Compare tariff-blind constant-demand baseline vs. ToU-optimized MILP + startup sweep."""
    avg_tariff = sum(tariff_dollar_kwh) / len(tariff_dollar_kwh)
    flat_schedule = solve_fixed_pump_tou_schedule(
        pumps_df,
        [avg_tariff] * len(tariff_dollar_kwh),
        demand_m3h,
        v_init_m3,
        v_min_m3,
        v_max_m3,
        startup_cost_dollar=startup_cost_dollar,
        solver_cfg=solver_cfg,
    )
    p_map = {str(r.pump_id): float(r.power_kw) for r in pumps_df.itertuples(index=False)}
    # Evaluate tariff-blind schedule under true ToU prices
    flat_cost = sum(
        tariff_dollar_kwh[t] * p_map[p] * flat_schedule.pump_on_matrix[p][t]
        for p in p_map
        for t in range(len(tariff_dollar_kwh))
    )
    flat_peak_kwh = sum(
        p_map[p] * flat_schedule.pump_on_matrix[p][t]
        for p in p_map
        for t, tr in enumerate(tariff_dollar_kwh)
        if tr >= peak_tariff_threshold
    )

    tou_res = solve_fixed_pump_tou_schedule(
        pumps_df,
        tariff_dollar_kwh,
        demand_m3h,
        v_init_m3,
        v_min_m3,
        v_max_m3,
        startup_cost_dollar=startup_cost_dollar,
        solver_cfg=solver_cfg,
    )
    tou_peak_kwh = sum(
        p_map[p] * tou_res.pump_on_matrix[p][t]
        for p in p_map
        for t, tr in enumerate(tariff_dollar_kwh)
        if tr >= peak_tariff_threshold
    )

    sweep: list[StartupPenaltyPoint] = []
    for sp in startup_penalties:
        r = solve_fixed_pump_tou_schedule(
            pumps_df,
            tariff_dollar_kwh,
            demand_m3h,
            v_init_m3,
            v_min_m3,
            v_max_m3,
            startup_cost_dollar=float(sp),
            solver_cfg=solver_cfg,
        )
        pk = sum(
            p_map[p] * r.pump_on_matrix[p][t]
            for p in p_map
            for t, tr in enumerate(tariff_dollar_kwh)
            if tr >= peak_tariff_threshold
        )
        sweep.append(
            StartupPenaltyPoint(
                startup_cost_dollar=float(sp),
                status=r.status,
                total_energy_cost_dollar=r.total_energy_cost_dollar,
                total_startups=r.total_startups,
                total_kwh=r.total_kwh,
                peak_hour_kwh=round(pk, 1),
            )
        )

    daily_save = flat_cost - tou_res.total_energy_cost_dollar
    save_pct = (daily_save / flat_cost) * 100.0 if flat_cost > 0 else 0.0
    return PumpTariffComparisonResult(
        tou_result=tou_res,
        flat_baseline_cost_dollar=round(flat_cost, 2),
        flat_baseline_peak_kwh=round(flat_peak_kwh, 1),
        tou_peak_kwh=round(tou_peak_kwh, 1),
        daily_savings_dollar=round(daily_save, 2),
        annual_savings_dollar=round(daily_save * 365.0, 2),
        savings_pct=round(save_pct, 1),
        startup_sweep=sweep,
    )
