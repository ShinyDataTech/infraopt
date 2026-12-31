"""Recipe 6.2: Multi-period pump unit commitment MILP with startup, min-up, and symmetry breaking."""

import time

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class UnitCommitmentResult(BaseModel):
    status: str
    total_cost_dollar: float
    energy_cost_dollar: float
    startup_cost_dollar: float
    lp_relaxation_bound: float
    integrality_gap_pct: float
    solve_time_ms: float
    unit_on: dict[str, list[int]]
    unit_flow_m3h: dict[str, list[float]]


def solve_pump_unit_commitment(
    units_df: pd.DataFrame,
    hourly_demand_m3h: list[float],
    tariffs_dollar_kwh: list[float],
    use_symmetry_breaking: bool = True,
    use_tight_big_m: bool = True,
    solver_cfg: SolverConfig | None = None,
) -> UnitCommitmentResult:
    """Schedule parallel pumps with startup costs, minimum up-times, and symmetry breaking."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=30.0, mip_rel_gap=0.0)
    T = len(hourly_demand_m3h)
    df = units_df.copy()
    df["unit_id"] = df["unit_id"].astype(str)
    units = df["unit_id"].tolist()
    u_idx = df.set_index("unit_id")

    pmin = u_idx["min_output_m3h"].astype(float).to_dict()
    pmax = u_idx["max_output_m3h"].astype(float).to_dict()
    kcoeff = u_idx["power_coeff_kw_per_m3h"].astype(float).to_dict()
    noload = u_idx["no_load_kw"].astype(float).to_dict()
    scost = u_idx["startup_cost_dollar"].astype(float).to_dict()
    min_up = u_idx["min_up_hours"].astype(int).to_dict()

    def build_model(relaxed: bool = False) -> pyo.ConcreteModel:
        m = pyo.ConcreteModel()
        m.U = pyo.Set(initialize=units)
        m.T = pyo.RangeSet(0, T - 1)
        dom = pyo.UnitInterval if relaxed else pyo.Binary
        m.on = pyo.Var(m.U, m.T, domain=dom)
        m.su = pyo.Var(m.U, m.T, domain=dom)
        m.q = pyo.Var(m.U, m.T, domain=pyo.NonNegativeReals)

        m.dem = pyo.Constraint(
            m.T, rule=lambda mdl, t: sum(mdl.q[u, t] for u in mdl.U) >= float(hourly_demand_m3h[t])
        )
        m.lb_link = pyo.Constraint(
            m.U, m.T, rule=lambda mdl, u, t: mdl.q[u, t] >= pmin[u] * mdl.on[u, t]
        )
        if use_tight_big_m:
            m.ub_link = pyo.Constraint(
                m.U, m.T, rule=lambda mdl, u, t: mdl.q[u, t] <= pmax[u] * mdl.on[u, t]
            )
        else:
            huge_m = 5000.0
            m.ub_link = pyo.Constraint(
                m.U, m.T, rule=lambda mdl, u, t: mdl.q[u, t] <= huge_m * mdl.on[u, t]
            )
            m.cap_real = pyo.Constraint(
                m.U, m.T, rule=lambda mdl, u, t: mdl.q[u, t] <= pmax[u]
            )

        def startup_rule(mdl, u, t):
            if t == 0:
                return mdl.su[u, t] >= mdl.on[u, t]
            return mdl.su[u, t] >= mdl.on[u, t] - mdl.on[u, t - 1]

        m.startup = pyo.Constraint(m.U, m.T, rule=startup_rule)

        m.min_up_con = pyo.ConstraintList()
        for u in units:
            mu = min_up[u]
            for t in range(T):
                end = min(T, t + mu)
                for tau in range(t, end):
                    m.min_up_con.add(m.on[u, tau] >= m.su[u, t])

        if use_symmetry_breaking and "sym_group" in df.columns:
            m.sym = pyo.ConstraintList()
            for _, grp in df.groupby("sym_group"):
                g_units = grp["unit_id"].tolist()
                for k in range(len(g_units) - 1):
                    for t in range(T):
                        m.sym.add(m.on[g_units[k], t] >= m.on[g_units[k + 1], t])

        m.energy_expr = sum(
            float(tariffs_dollar_kwh[t]) * (noload[u] * m.on[u, t] + kcoeff[u] * m.q[u, t])
            for u in m.U
            for t in m.T
        )
        m.startup_expr = sum(scost[u] * m.su[u, t] for u in m.U for t in m.T)
        m.obj = pyo.Objective(expr=m.energy_expr + m.startup_expr, sense=pyo.minimize)
        return m

    # LP relaxation bound
    m_lp = build_model(relaxed=True)
    meta_lp = solve_pyomo_model(m_lp, SolverConfig(backend="highs", time_limit_s=10.0))
    lp_bound = float(pyo.value(m_lp.obj)) if meta_lp.termination.lower() == "optimal" else 0.0

    # MILP solve
    t0 = time.perf_counter()
    m_milp = build_model(relaxed=False)
    meta = solve_pyomo_model(m_milp, cfg)
    solve_ms = (time.perf_counter() - t0) * 1000.0

    if not is_optimal_or_feasible(meta.termination):
        return UnitCommitmentResult(
            status=meta.termination,
            total_cost_dollar=0.0,
            energy_cost_dollar=0.0,
            startup_cost_dollar=0.0,
            lp_relaxation_bound=round(lp_bound, 2),
            integrality_gap_pct=0.0,
            solve_time_ms=round(solve_ms, 2),
            unit_on={},
            unit_flow_m3h={},
        )

    tot = float(pyo.value(m_milp.obj))
    e_cost = float(pyo.value(m_milp.energy_expr))
    s_cost = float(pyo.value(m_milp.startup_expr))
    gap_pct = ((tot - lp_bound) / tot * 100.0) if tot > 1e-6 else 0.0

    return UnitCommitmentResult(
        status=meta.termination,
        total_cost_dollar=round(tot, 2),
        energy_cost_dollar=round(e_cost, 2),
        startup_cost_dollar=round(s_cost, 2),
        lp_relaxation_bound=round(lp_bound, 2),
        integrality_gap_pct=round(max(0.0, gap_pct), 2),
        solve_time_ms=round(solve_ms, 2),
        unit_on={u: [int(round(float(pyo.value(m_milp.on[u, t])))) for t in range(T)] for u in units},
        unit_flow_m3h={
            u: [round(float(pyo.value(m_milp.q[u, t])), 2) for t in range(T)] for u in units
        },
    )
