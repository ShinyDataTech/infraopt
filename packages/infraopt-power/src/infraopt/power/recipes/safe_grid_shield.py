"""Recipes 4.12 & 4.12b: Convex QP safety shield & 24-hour shielded RL inverter episode."""

import numpy as np
from pydantic import BaseModel
from scipy.optimize import minimize


class GridShieldResult(BaseModel):
    status: str
    raw_dispatch_mw: list[float]
    safe_dispatch_mw: list[float]
    net_power_mw: float
    import_limit_mw: float
    export_limit_mw: float
    intervention_norm_mw: float
    was_modified: bool


class GridShieldStepRecord(BaseModel):
    hour: int
    raw_inv1_mw: float
    raw_inv2_mw: float
    safe_inv1_mw: float
    safe_inv2_mw: float
    net_feeder_raw_mw: float
    net_feeder_safe_mw: float
    soc_mwh: float
    intervention_norm_mw: float
    was_modified: bool


class GridShieldEpisodeResult(BaseModel):
    status: str
    total_hours: int
    interventions_count: int
    raw_violations_prevented: int
    total_intervention_l2_mw: float
    max_intervention_mw: float
    min_soc_mwh: float
    max_soc_mwh: float
    max_safe_export_mw: float
    max_safe_import_mw: float
    raw_cost_dollar: float
    safe_cost_dollar: float
    steps: list[GridShieldStepRecord]


def project_safe_grid_dispatch(
    raw_dispatch_mw: list[float],
    min_dispatch_mw: list[float],
    max_dispatch_mw: list[float],
    feeder_import_limit_mw: float,
    feeder_export_limit_mw: float,
    tol: float = 1e-3,
) -> GridShieldResult:
    """Project an arbitrary RL/ML inverter dispatch onto the nearest grid-safe plan."""
    p_raw = np.asarray(raw_dispatch_mw, dtype=float)
    lb = np.asarray(min_dispatch_mw, dtype=float)
    ub = np.asarray(max_dispatch_mw, dtype=float)
    raw_sum = float(np.sum(p_raw))

    if (
        float(np.sum(lb)) > feeder_export_limit_mw + tol
        or float(np.sum(ub)) < -feeder_import_limit_mw - tol
    ):
        return GridShieldResult(
            status="infeasible_bounds",
            raw_dispatch_mw=[round(float(v), 3) for v in p_raw],
            safe_dispatch_mw=[],
            net_power_mw=0.0,
            import_limit_mw=round(float(feeder_import_limit_mw), 2),
            export_limit_mw=round(float(feeder_export_limit_mw), 2),
            intervention_norm_mw=0.0,
            was_modified=False,
        )

    if (
        np.all(p_raw >= lb - tol)
        and np.all(p_raw <= ub + tol)
        and -feeder_import_limit_mw - tol <= raw_sum <= feeder_export_limit_mw + tol
    ):
        return GridShieldResult(
            status="pass_through",
            raw_dispatch_mw=[round(float(v), 3) for v in p_raw],
            safe_dispatch_mw=[round(float(v), 3) for v in p_raw],
            net_power_mw=round(raw_sum, 3),
            import_limit_mw=round(float(feeder_import_limit_mw), 2),
            export_limit_mw=round(float(feeder_export_limit_mw), 2),
            intervention_norm_mw=0.0,
            was_modified=False,
        )

    bounds = list(zip(lb.tolist(), ub.tolist(), strict=True))

    def objective(p: np.ndarray) -> float:
        d = p - p_raw
        return 0.5 * float(np.dot(d, d))

    def gradient(p: np.ndarray) -> np.ndarray:
        return p - p_raw

    constraints = [
        {
            "type": "ineq",
            "fun": lambda p: float(feeder_export_limit_mw) - float(np.sum(p)),
            "jac": lambda p: -np.ones_like(p),
        },
        {
            "type": "ineq",
            "fun": lambda p: float(np.sum(p)) + float(feeder_import_limit_mw),
            "jac": lambda p: np.ones_like(p),
        },
    ]

    x0 = np.clip(p_raw, lb, ub)
    res = minimize(
        objective, x0, jac=gradient, method="SLSQP", bounds=bounds, constraints=constraints
    )
    p_safe = np.clip(res.x, lb, ub)
    norm = float(np.linalg.norm(p_safe - p_raw))

    return GridShieldResult(
        status="projected" if res.success else str(res.message),
        raw_dispatch_mw=[round(float(v), 3) for v in p_raw],
        safe_dispatch_mw=[round(float(v), 3) for v in p_safe],
        net_power_mw=round(float(np.sum(p_safe)), 3),
        import_limit_mw=round(float(feeder_import_limit_mw), 2),
        export_limit_mw=round(float(feeder_export_limit_mw), 2),
        intervention_norm_mw=round(norm, 3),
        was_modified=norm > tol,
    )


def simulate_grid_shield_episode(
    raw_inv1_mw: list[float],
    raw_inv2_mw: list[float],
    load_mw: list[float],
    pv_mw: list[float],
    prices_dollar_mwh: list[float],
    soc_init_mwh: float = 10.0,
    e_min_mwh: float = 2.0,
    e_max_mwh: float = 20.0,
    p_min_mw: tuple[float, float] = (-5.0, -5.0),
    p_max_mw: tuple[float, float] = (8.0, 8.0),
    feeder_import_limit_mw: float = 14.5,
    feeder_export_limit_mw: float = 10.0,
    dt_h: float = 1.0,
) -> GridShieldEpisodeResult:
    """Simulate a 24-hour RL inverter/BESS episode shielded by feeder thermal and SoC bounds."""
    soc = float(soc_init_mwh)
    soc_raw = float(soc_init_mwh)
    steps: list[GridShieldStepRecord] = []
    interventions = 0
    raw_violations = 0
    tot_l2 = 0.0
    max_int = 0.0
    raw_cost = 0.0
    safe_cost = 0.0

    for t in range(len(raw_inv1_mw)):
        r1, r2 = float(raw_inv1_mw[t]), float(raw_inv2_mw[t])
        base_net_export = float(pv_mw[t]) - float(load_mw[t])
        # Dynamic SoC-adjusted bounds: positive = discharge/export, negative = charge/import
        soc_dis_cap = max(0.0, (soc - e_min_mwh) / dt_h)
        soc_ch_cap = max(0.0, (e_max_mwh - soc) / dt_h)

        # Total inverter power bounds combined with per-inverter bounds
        lb = [max(p_min_mw[0], -soc_ch_cap), max(p_min_mw[1], -soc_ch_cap)]
        ub = [min(p_max_mw[0], soc_dis_cap), min(p_max_mw[1], soc_dis_cap)]

        # Feeder limit expressed in inverter sum: -import_lim <= base_net_export + p1 + p2 <= export_lim
        eff_export = min(feeder_export_limit_mw - base_net_export, soc_dis_cap)
        eff_import = min(feeder_import_limit_mw + base_net_export, soc_ch_cap)
        # Ensure non-empty feasibility window
        if eff_export < -eff_import:
            eff_export = -eff_import

        # Count raw violations (feeder or box/SoC)
        net_raw = base_net_export + r1 + r2
        soc_raw_next = soc_raw - (r1 + r2) * dt_h
        if (
            net_raw > feeder_export_limit_mw + 1e-3
            or net_raw < -feeder_import_limit_mw - 1e-3
            or r1 < p_min_mw[0] - 1e-3
            or r1 > p_max_mw[0] + 1e-3
            or r2 < p_min_mw[1] - 1e-3
            or r2 > p_max_mw[1] + 1e-3
            or soc_raw_next < e_min_mwh - 1e-3
            or soc_raw_next > e_max_mwh + 1e-3
        ):
            raw_violations += 1
        soc_raw = soc_raw_next

        res = project_safe_grid_dispatch(
            raw_dispatch_mw=[r1, r2],
            min_dispatch_mw=lb,
            max_dispatch_mw=ub,
            feeder_import_limit_mw=eff_import,
            feeder_export_limit_mw=eff_export,
        )
        s1, s2 = res.safe_dispatch_mw if res.safe_dispatch_mw else [0.0, 0.0]
        net_safe = base_net_export + s1 + s2
        soc = max(e_min_mwh, min(e_max_mwh, soc - (s1 + s2) * dt_h))

        if res.was_modified:
            interventions += 1
        tot_l2 += res.intervention_norm_mw
        max_int = max(max_int, res.intervention_norm_mw)

        # Positive cost = net import * price
        raw_cost += (-net_raw) * float(prices_dollar_mwh[t]) * dt_h
        safe_cost += (-net_safe) * float(prices_dollar_mwh[t]) * dt_h

        steps.append(
            GridShieldStepRecord(
                hour=t,
                raw_inv1_mw=round(r1, 2),
                raw_inv2_mw=round(r2, 2),
                safe_inv1_mw=round(s1, 2),
                safe_inv2_mw=round(s2, 2),
                net_feeder_raw_mw=round(net_raw, 2),
                net_feeder_safe_mw=round(net_safe, 2),
                soc_mwh=round(soc, 2),
                intervention_norm_mw=round(res.intervention_norm_mw, 3),
                was_modified=res.was_modified,
            )
        )

    socs = [st.soc_mwh for st in steps]
    nets = [st.net_feeder_safe_mw for st in steps]
    return GridShieldEpisodeResult(
        status="ok",
        total_hours=len(steps),
        interventions_count=interventions,
        raw_violations_prevented=raw_violations,
        total_intervention_l2_mw=round(tot_l2, 2),
        max_intervention_mw=round(max_int, 2),
        min_soc_mwh=round(min(socs), 2) if socs else 0.0,
        max_soc_mwh=round(max(socs), 2) if socs else 0.0,
        max_safe_export_mw=round(max(nets), 2) if nets else 0.0,
        max_safe_import_mw=round(max(0.0, -min(nets)), 2) if nets else 0.0,
        raw_cost_dollar=round(raw_cost, 2),
        safe_cost_dollar=round(safe_cost, 2),
        steps=steps,
    )
