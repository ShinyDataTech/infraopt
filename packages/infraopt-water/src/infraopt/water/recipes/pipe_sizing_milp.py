"""Recipe 3.2: Discrete commercial nominal diameter (DN) pipe sizing MILP."""

import math

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class PipeSelection(BaseModel):
    pipe_id: str
    dn_label: str
    diameter_m: float
    velocity_ms: float
    head_loss_m: float
    capex_annual_nzd: float


class DiscretePipeSizingResult(BaseModel):
    status: str
    total_annual_cost_nzd: float
    total_capex_annual_nzd: float
    total_opex_annual_nzd: float
    total_head_loss_m: float
    selections: list[PipeSelection]


def solve_discrete_pipe_sizing(
    pipes_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    opex_per_m_head_nzd_yr: float = 12_000.0,
    max_velocity_ms: float = 2.5,
    max_total_head_loss_m: float = 40.0,
    solver_cfg: SolverConfig | None = None,
) -> DiscretePipeSizingResult:
    """Select optimal commercial nominal diameters (DN) minimizing CapEx + pumping OpEx."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    pipes = pipes_df["pipe_id"].astype(str).tolist()
    dns = catalog_df["dn_label"].astype(str).tolist()
    pipe_map = {str(r.pipe_id): r for r in pipes_df.itertuples(index=False)}
    cat_map = {str(r.dn_label): r for r in catalog_df.itertuples(index=False)}

    valid_pairs: list[tuple[str, str]] = []
    cap_cost: dict[tuple[str, str], float] = {}
    hf_map: dict[tuple[str, str], float] = {}
    vel_map: dict[tuple[str, str], float] = {}

    for pid in pipes:
        pr = pipe_map[pid]
        L = float(pr.length_m)
        Q = float(pr.flow_m3s)
        for dn in dns:
            cr = cat_map[dn]
            D = float(cr.diameter_m)
            C = float(cr.hazen_c)
            vel = (4.0 * Q) / (math.pi * D * D)
            if vel > max_velocity_ms + 1e-6:
                continue
            hf = 10.67 * L * (Q**1.852) / ((C**1.852) * (D**4.87))
            cap = float(cr.annual_cost_per_m_nzd) * L
            valid_pairs.append((pid, dn))
            cap_cost[(pid, dn)] = cap
            hf_map[(pid, dn)] = hf
            vel_map[(pid, dn)] = vel

    if not valid_pairs:
        return DiscretePipeSizingResult(
            status="infeasible_velocity",
            total_annual_cost_nzd=0.0,
            total_capex_annual_nzd=0.0,
            total_opex_annual_nzd=0.0,
            total_head_loss_m=0.0,
            selections=[],
        )

    model = pyo.ConcreteModel()
    model.I = pyo.Set(initialize=pipes)
    model.P = pyo.Set(initialize=valid_pairs, dimen=2)
    model.y = pyo.Var(model.P, domain=pyo.Binary)

    model.obj = pyo.Objective(
        expr=sum((cap_cost[p] + opex_per_m_head_nzd_yr * hf_map[p]) * model.y[p] for p in model.P),
        sense=pyo.minimize,
    )
    model.one_dn = pyo.Constraint(
        model.I, rule=lambda m, pid: sum(m.y[(i, d)] for (i, d) in m.P if i == pid) == 1
    )
    model.head_cap = pyo.Constraint(
        expr=sum(hf_map[p] * model.y[p] for p in model.P) <= max_total_head_loss_m
    )

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return DiscretePipeSizingResult(
            status=meta.termination,
            total_annual_cost_nzd=0.0,
            total_capex_annual_nzd=0.0,
            total_opex_annual_nzd=0.0,
            total_head_loss_m=0.0,
            selections=[],
        )

    selections: list[PipeSelection] = []
    tot_cap = 0.0
    tot_hf = 0.0
    for pid, dn in model.P:
        if float(pyo.value(model.y[(pid, dn)])) > 0.5:
            c_val = cap_cost[(pid, dn)]
            hf_val = hf_map[(pid, dn)]
            tot_cap += c_val
            tot_hf += hf_val
            selections.append(
                PipeSelection(
                    pipe_id=pid,
                    dn_label=dn,
                    diameter_m=float(cat_map[dn].diameter_m),
                    velocity_ms=round(vel_map[(pid, dn)], 3),
                    head_loss_m=round(hf_val, 3),
                    capex_annual_nzd=round(c_val, 2),
                )
            )

    tot_op = opex_per_m_head_nzd_yr * tot_hf
    return DiscretePipeSizingResult(
        status=meta.termination,
        total_annual_cost_nzd=round(tot_cap + tot_op, 2),
        total_capex_annual_nzd=round(tot_cap, 2),
        total_opex_annual_nzd=round(tot_op, 2),
        total_head_loss_m=round(tot_hf, 2),
        selections=selections,
    )
