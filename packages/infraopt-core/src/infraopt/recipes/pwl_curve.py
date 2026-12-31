"""Recipe 7.1: Piecewise linear pump scheduling MILP under time-of-use tariffs."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class PWLPumpResult(BaseModel):
    status: str
    total_energy_cost: float
    total_volume_m3: float
    hourly_flow_m3h: list[float]
    hourly_power_kw: list[float]


def solve_pwl_pump_schedule(
    breakpoints_df: pd.DataFrame,
    tariff_dollar_kwh: list[float],
    target_volume_m3: float,
    solver_cfg: SolverConfig | None = None,
) -> PWLPumpResult:
    """Schedule a variable-speed pump using an explicit solver-portable PWL curve."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    bp = breakpoints_df.sort_values("flow_m3h").reset_index(drop=True)
    Q = bp["flow_m3h"].astype(float).tolist()
    P = bp["power_kw"].astype(float).tolist()
    K = len(Q) - 1
    T = len(tariff_dollar_kwh)

    model = pyo.ConcreteModel()
    model.T = pyo.RangeSet(0, T - 1)
    model.S = pyo.RangeSet(0, K - 1)

    model.z = pyo.Var(model.T, model.S, domain=pyo.Binary)
    model.alpha = pyo.Var(model.T, model.S, domain=pyo.UnitInterval)
    model.q = pyo.Var(model.T, domain=pyo.NonNegativeReals)
    model.p = pyo.Var(model.T, domain=pyo.NonNegativeReals)

    model.obj = pyo.Objective(
        expr=sum(float(tariff_dollar_kwh[t]) * model.p[t] for t in model.T),
        sense=pyo.minimize,
    )
    model.volume_req = pyo.Constraint(
        expr=sum(model.q[t] for t in model.T) >= float(target_volume_m3)
    )
    model.one_seg = pyo.Constraint(
        model.T, rule=lambda m, t: sum(m.z[t, k] for k in m.S) == 1
    )
    model.alpha_link = pyo.Constraint(
        model.T, model.S, rule=lambda m, t, k: m.alpha[t, k] <= m.z[t, k]
    )
    model.q_interp = pyo.Constraint(
        model.T,
        rule=lambda m, t: m.q[t]
        == sum(Q[k] * m.z[t, k] + (Q[k + 1] - Q[k]) * m.alpha[t, k] for k in m.S),
    )
    model.p_interp = pyo.Constraint(
        model.T,
        rule=lambda m, t: m.p[t]
        == sum(P[k] * m.z[t, k] + (P[k + 1] - P[k]) * m.alpha[t, k] for k in m.S),
    )

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return PWLPumpResult(
            status=meta.termination,
            total_energy_cost=0.0,
            total_volume_m3=0.0,
            hourly_flow_m3h=[],
            hourly_power_kw=[],
        )

    flows = [round(float(pyo.value(model.q[t])), 2) for t in model.T]
    powers = [round(float(pyo.value(model.p[t])), 2) for t in model.T]
    return PWLPumpResult(
        status=meta.termination,
        total_energy_cost=round(float(pyo.value(model.obj)), 2),
        total_volume_m3=round(sum(flows), 2),
        hourly_flow_m3h=flows,
        hourly_power_kw=powers,
    )


class TieredTariffResult(BaseModel):
    status: str
    total_cost_dollar: float
    standby_cost_dollar: float
    energy_cost_dollar: float
    hourly_mode: list[str]
    hourly_flow_m3h: list[float]
    tier_allocations_m3h: dict[str, list[float]]


def solve_tiered_tariff_disjunctive(
    tiers_df: pd.DataFrame,
    hourly_demands_m3h: list[float],
    standby_cost_dollar: float = 15.0,
    min_active_flow_m3h: float = 20.0,
    max_flow_m3h: float = 160.0,
    solver_cfg: SolverConfig | None = None,
) -> TieredTariffResult:
    """Solve progressive block-tiered pricing with disjunctive OFF vs. ACTIVE [Q_min, Q_max] mode."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    tdf = tiers_df.sort_values("upper_flow_m3h").reset_index(drop=True)
    tier_ids = tdf["tier_id"].astype(str).tolist()
    uppers = tdf["upper_flow_m3h"].astype(float).tolist()
    rates = tdf["unit_rate_dollar_m3"].astype(float).tolist()
    widths = [uppers[0]] + [uppers[k] - uppers[k - 1] for k in range(1, len(uppers))]

    T = len(hourly_demands_m3h)
    K = len(tier_ids)

    m = pyo.ConcreteModel()
    m.T = pyo.RangeSet(0, T - 1)
    m.K = pyo.RangeSet(0, K - 1)

    m.is_on = pyo.Var(m.T, domain=pyo.Binary)
    m.q = pyo.Var(m.T, domain=pyo.NonNegativeReals)
    m.b = pyo.Var(m.T, m.K, domain=pyo.NonNegativeReals, bounds=lambda _, t, k: (0.0, widths[k]))

    # Disjunctive domain: if is_on=0 => q=0; if is_on=1 => min_active <= q <= max_flow
    m.q_lb = pyo.Constraint(m.T, rule=lambda mdl, t: mdl.q[t] >= min_active_flow_m3h * mdl.is_on[t])
    m.q_ub = pyo.Constraint(m.T, rule=lambda mdl, t: mdl.q[t] <= max_flow_m3h * mdl.is_on[t])
    m.dem = pyo.Constraint(m.T, rule=lambda mdl, t: mdl.q[t] >= float(hourly_demands_m3h[t]))
    m.tier_sum = pyo.Constraint(m.T, rule=lambda mdl, t: sum(mdl.b[t, k] for k in mdl.K) == mdl.q[t])

    m.standby_expr = sum(standby_cost_dollar * m.is_on[t] for t in m.T)
    m.energy_expr = sum(rates[k] * m.b[t, k] for t in m.T for k in m.K)
    m.obj = pyo.Objective(expr=m.standby_expr + m.energy_expr, sense=pyo.minimize)

    meta = solve_pyomo_model(m, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return TieredTariffResult(
            status=meta.termination,
            total_cost_dollar=0.0,
            standby_cost_dollar=0.0,
            energy_cost_dollar=0.0,
            hourly_mode=[],
            hourly_flow_m3h=[],
            tier_allocations_m3h={},
        )

    modes = ["ACTIVE" if float(pyo.value(m.is_on[t])) > 0.5 else "OFF" for t in m.T]
    flows = [round(float(pyo.value(m.q[t])), 2) for t in m.T]
    tier_alloc = {
        tier_ids[k]: [round(float(pyo.value(m.b[t, k])), 2) for t in m.T] for k in range(K)
    }
    return TieredTariffResult(
        status=meta.termination,
        total_cost_dollar=round(float(pyo.value(m.obj)), 2),
        standby_cost_dollar=round(float(pyo.value(m.standby_expr)), 2),
        energy_cost_dollar=round(float(pyo.value(m.energy_expr)), 2),
        hourly_mode=modes,
        hourly_flow_m3h=flows,
        tier_allocations_m3h=tier_alloc,
    )


def evaluate_pwl_approximation_error(
    breakpoint_counts: list[int] | None = None,
    q_max: float = 160.0,
    n_eval: int = 200,
) -> list[dict[str, float | int]]:
    """Measure PWL approximation error against a nonlinear pump curve P(Q) = 8 + 0.14*Q + 0.0014*Q^2."""
    import numpy as np

    counts = breakpoint_counts or [3, 5, 9, 17]
    q_grid = np.linspace(0.0, q_max, n_eval)

    def true_power(q: np.ndarray) -> np.ndarray:
        return np.where(q <= 1e-9, 0.0, 8.0 + 0.14 * q + 0.0014 * (q**2))

    p_true = true_power(q_grid)
    results: list[dict[str, float | int]] = []
    for n_bp in counts:
        q_bp = np.linspace(0.0, q_max, n_bp)
        p_bp = true_power(q_bp)
        p_pwl = np.interp(q_grid, q_bp, p_bp)
        err = np.abs(p_pwl - p_true)
        results.append(
            {
                "n_breakpoints": int(n_bp),
                "n_segments": int(n_bp - 1),
                "max_error_kw": round(float(np.max(err)), 3),
                "mae_kw": round(float(np.mean(err)), 3),
                "rmse_kw": round(float(np.sqrt(np.mean(err**2))), 3),
            }
        )
    return results
