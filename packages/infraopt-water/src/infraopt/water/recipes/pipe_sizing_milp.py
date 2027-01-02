"""Recipe 3.2: Discrete commercial DN pipe sizing MILP, continuous NLP, and Pareto sweep."""

import math

import numpy as np
import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel
from scipy.optimize import minimize

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class PipeSelection(BaseModel):
    pipe_id: str
    dn_label: str
    diameter_m: float
    velocity_ms: float
    head_loss_m: float
    capex_annual_dollar: float


class DiscretePipeSizingResult(BaseModel):
    status: str
    total_annual_cost_dollar: float
    total_capex_annual_dollar: float
    total_opex_annual_dollar: float
    total_head_loss_m: float
    selections: list[PipeSelection]


class ContinuousPipeItem(BaseModel):
    pipe_id: str
    optimal_diameter_m: float
    velocity_ms: float
    head_loss_m: float
    capex_annual_dollar: float


class ContinuousPipeResult(BaseModel):
    status: str
    total_annual_cost_dollar: float
    total_capex_annual_dollar: float
    total_opex_annual_dollar: float
    total_head_loss_m: float
    pipes: list[ContinuousPipeItem]


class HeadLossParetoPoint(BaseModel):
    max_head_loss_m: float
    status: str
    actual_head_loss_m: float
    capex_annual_dollar: float
    opex_annual_dollar: float
    total_annual_cost_dollar: float


def solve_discrete_pipe_sizing(
    pipes_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    opex_per_m_head_dollar_yr: float = 12_000.0,
    max_velocity_ms: float = 2.5,
    max_total_head_loss_m: float = 40.0,
    solver_cfg: SolverConfig | None = None,
) -> DiscretePipeSizingResult:
    """Select optimal commercial nominal diameters (DN) minimizing CapEx + pumping OpEx."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    open_df = pipes_df[pipes_df["flow_m3s"].astype(float) > 0.0].copy()
    if open_df.empty:
        open_df = pipes_df.copy()
    pipes = open_df["pipe_id"].astype(str).tolist()
    dns = catalog_df["dn_label"].astype(str).tolist()
    pipe_map = {str(r.pipe_id): r for r in open_df.itertuples(index=False)}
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
            cap = float(cr.annual_cost_per_m_dollar) * L
            valid_pairs.append((pid, dn))
            cap_cost[(pid, dn)] = cap
            hf_map[(pid, dn)] = hf
            vel_map[(pid, dn)] = vel

    if not valid_pairs:
        return DiscretePipeSizingResult(
            status="infeasible_velocity",
            total_annual_cost_dollar=0.0,
            total_capex_annual_dollar=0.0,
            total_opex_annual_dollar=0.0,
            total_head_loss_m=0.0,
            selections=[],
        )

    model = pyo.ConcreteModel()
    model.I = pyo.Set(initialize=pipes)
    model.P = pyo.Set(initialize=valid_pairs, dimen=2)
    model.y = pyo.Var(model.P, domain=pyo.Binary)

    model.obj = pyo.Objective(
        expr=sum((cap_cost[p] + opex_per_m_head_dollar_yr * hf_map[p]) * model.y[p] for p in model.P),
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
            total_annual_cost_dollar=0.0,
            total_capex_annual_dollar=0.0,
            total_opex_annual_dollar=0.0,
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
                    capex_annual_dollar=round(c_val, 2),
                )
            )

    selections.sort(key=lambda s: s.pipe_id)
    tot_op = opex_per_m_head_dollar_yr * tot_hf
    return DiscretePipeSizingResult(
        status=meta.termination,
        total_annual_cost_dollar=round(tot_cap + tot_op, 2),
        total_capex_annual_dollar=round(tot_cap, 2),
        total_opex_annual_dollar=round(tot_op, 2),
        total_head_loss_m=round(tot_hf, 2),
        selections=selections,
    )


def solve_continuous_pipe_sizing(
    pipes_df: pd.DataFrame,
    cost_coeff: float = 520.0,
    cost_exp: float = 1.42,
    hazen_c: float = 135.0,
    opex_per_m_head_dollar_yr: float = 12_000.0,
    max_velocity_ms: float = 2.5,
    max_total_head_loss_m: float = 40.0,
    min_diam_m: float = 0.14,
    max_diam_m: float = 0.65,
) -> ContinuousPipeResult:
    """Solve smooth continuous pipe-diameter NLP via SLSQP minimizing CapEx + pumping OpEx."""
    open_df = pipes_df[pipes_df["flow_m3s"].astype(float) > 0.0].reset_index(drop=True)
    pids = open_df["pipe_id"].astype(str).tolist()
    L = open_df["length_m"].astype(float).to_numpy()
    Q = open_df["flow_m3s"].astype(float).to_numpy()

    d_min_vel = np.sqrt((4.0 * Q) / (math.pi * max_velocity_ms))
    lb = np.maximum(min_diam_m, d_min_vel)
    ub = np.full(len(pids), max_diam_m, dtype=float)
    bounds = list(zip(lb.tolist(), ub.tolist(), strict=True))

    k_hf = 10.67 * L * (Q**1.852) / (hazen_c**1.852)

    def head_loss_vec(d: np.ndarray) -> np.ndarray:
        return k_hf / (d**4.87)

    obj_scale = max(float(np.sum(cost_coeff * (ub**cost_exp) * L)), 1.0)

    def obj(d: np.ndarray) -> float:
        cap = float(np.sum(cost_coeff * (d**cost_exp) * L))
        op = opex_per_m_head_dollar_yr * float(np.sum(head_loss_vec(d)))
        return (cap + op) / obj_scale

    def obj_grad(d: np.ndarray) -> np.ndarray:
        d_cap = cost_coeff * cost_exp * (d ** (cost_exp - 1.0)) * L
        d_op = opex_per_m_head_dollar_yr * (-4.87 * k_hf / (d**5.87))
        return (d_cap + d_op) / obj_scale

    con_scale = max(float(max_total_head_loss_m), 1.0)
    cons = {
        "type": "ineq",
        "fun": lambda d: (max_total_head_loss_m - float(np.sum(head_loss_vec(d)))) / con_scale,
        "jac": lambda d: (4.87 * k_hf / (d**5.87)) / con_scale,
    }
    x0 = np.clip(lb * 1.25, lb, ub)
    if float(np.sum(head_loss_vec(x0))) > max_total_head_loss_m:
        x0 = 0.5 * (x0 + ub)
    res = minimize(
        obj,
        x0,
        jac=obj_grad,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"ftol": 1e-10, "maxiter": 300},
    )
    d_opt = np.clip(res.x, lb, ub)
    hf_opt = head_loss_vec(d_opt)
    cap_vec = cost_coeff * (d_opt**cost_exp) * L
    vel_vec = (4.0 * Q) / (math.pi * d_opt * d_opt)

    items = [
        ContinuousPipeItem(
            pipe_id=pids[i],
            optimal_diameter_m=round(float(d_opt[i]), 4),
            velocity_ms=round(float(vel_vec[i]), 3),
            head_loss_m=round(float(hf_opt[i]), 3),
            capex_annual_dollar=round(float(cap_vec[i]), 2),
        )
        for i in range(len(pids))
    ]
    tot_cap = float(np.sum(cap_vec))
    tot_hf = float(np.sum(hf_opt))
    tot_op = opex_per_m_head_dollar_yr * tot_hf

    return ContinuousPipeResult(
        status="optimal" if res.success else str(res.message),
        total_annual_cost_dollar=round(tot_cap + tot_op, 2),
        total_capex_annual_dollar=round(tot_cap, 2),
        total_opex_annual_dollar=round(tot_op, 2),
        total_head_loss_m=round(tot_hf, 2),
        pipes=items,
    )


def sweep_pipe_headloss_pareto(
    pipes_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    head_loss_caps_m: tuple[float, ...] = (12.0, 18.0, 25.0, 35.0, 50.0, 70.0),
    opex_per_m_head_dollar_yr: float = 12_000.0,
    max_velocity_ms: float = 2.5,
    solver_cfg: SolverConfig | None = None,
) -> list[HeadLossParetoPoint]:
    """Sweep maximum total head-loss caps to trace the CapEx vs. pumping OpEx trade-off."""
    points: list[HeadLossParetoPoint] = []
    for cap in head_loss_caps_m:
        res = solve_discrete_pipe_sizing(
            pipes_df,
            catalog_df,
            opex_per_m_head_dollar_yr=opex_per_m_head_dollar_yr,
            max_velocity_ms=max_velocity_ms,
            max_total_head_loss_m=float(cap),
            solver_cfg=solver_cfg,
        )
        if res.selections:
            points.append(
                HeadLossParetoPoint(
                    max_head_loss_m=float(cap),
                    status=res.status,
                    actual_head_loss_m=res.total_head_loss_m,
                    capex_annual_dollar=res.total_capex_annual_dollar,
                    opex_annual_dollar=res.total_opex_annual_dollar,
                    total_annual_cost_dollar=res.total_annual_cost_dollar,
                )
            )
    return points
