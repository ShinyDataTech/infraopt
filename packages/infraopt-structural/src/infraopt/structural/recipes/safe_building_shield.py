"""Recipes 5.12 & 5.12b: Convex QP comfort- & breaker-safe HVAC shield and 24h RL episode."""

import numpy as np
from pydantic import BaseModel
from scipy.optimize import minimize


class BuildingShieldResult(BaseModel):
    status: str
    raw_hvac_kw: list[float]
    safe_hvac_kw: list[float]
    total_site_kw: float
    switchboard_limit_kw: float
    intervention_norm_kw: float
    was_modified: bool


class BuildingShieldStepRecord(BaseModel):
    hour: int
    raw_hvac1_kw: float
    raw_hvac2_kw: float
    safe_hvac1_kw: float
    safe_hvac2_kw: float
    total_site_raw_kw: float
    total_site_safe_kw: float
    zone_temp_raw_c: float
    zone_temp_safe_c: float
    intervention_norm_kw: float
    was_modified: bool


class BuildingShieldEpisodeResult(BaseModel):
    status: str
    total_hours: int
    interventions_count: int
    breaker_violations_prevented: int
    max_safe_site_kw: float
    max_raw_site_kw: float
    switchboard_limit_kw: float
    min_safe_temp_c: float
    max_safe_temp_c: float
    total_intervention_l2_kw: float
    raw_cost_dollar: float
    safe_cost_dollar: float
    steps: list[BuildingShieldStepRecord]


def project_safe_hvac_control(
    raw_hvac_kw: list[float],
    min_hvac_kw: list[float],
    max_hvac_kw: list[float],
    base_load_kw: float,
    switchboard_limit_kw: float,
    min_total_hvac_floor_kw: float = 0.0,
    tol: float = 1e-3,
) -> BuildingShieldResult:
    """Project an arbitrary RL/ML HVAC dispatch onto the nearest breaker- and comfort-safe plan."""
    p_raw = np.asarray(raw_hvac_kw, dtype=float)
    lb = np.asarray(min_hvac_kw, dtype=float)
    ub = np.asarray(max_hvac_kw, dtype=float)
    max_hvac_sum = max(0.0, float(switchboard_limit_kw) - float(base_load_kw))
    raw_sum = float(np.sum(p_raw))

    if float(np.sum(lb)) > max_hvac_sum + tol or float(np.sum(ub)) < min_total_hvac_floor_kw - tol:
        return BuildingShieldResult(
            status="infeasible_bounds",
            raw_hvac_kw=[round(float(v), 2) for v in p_raw],
            safe_hvac_kw=[],
            total_site_kw=round(float(base_load_kw), 2),
            switchboard_limit_kw=round(float(switchboard_limit_kw), 2),
            intervention_norm_kw=0.0,
            was_modified=False,
        )

    if (
        np.all(p_raw >= lb - tol)
        and np.all(p_raw <= ub + tol)
        and min_total_hvac_floor_kw - tol <= raw_sum <= max_hvac_sum + tol
    ):
        return BuildingShieldResult(
            status="pass_through",
            raw_hvac_kw=[round(float(v), 2) for v in p_raw],
            safe_hvac_kw=[round(float(v), 2) for v in p_raw],
            total_site_kw=round(float(base_load_kw) + raw_sum, 2),
            switchboard_limit_kw=round(float(switchboard_limit_kw), 2),
            intervention_norm_kw=0.0,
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
            "fun": lambda p: max_hvac_sum - float(np.sum(p)),
            "jac": lambda p: -np.ones_like(p),
        },
        {
            "type": "ineq",
            "fun": lambda p: float(np.sum(p)) - float(min_total_hvac_floor_kw),
            "jac": lambda p: np.ones_like(p),
        },
    ]

    x0 = np.clip(p_raw, lb, ub)
    res = minimize(
        objective, x0, jac=gradient, method="SLSQP", bounds=bounds, constraints=constraints
    )
    p_safe = np.clip(res.x, lb, ub)
    norm = float(np.linalg.norm(p_safe - p_raw))

    return BuildingShieldResult(
        status="projected" if res.success else str(res.message),
        raw_hvac_kw=[round(float(v), 2) for v in p_raw],
        safe_hvac_kw=[round(float(v), 2) for v in p_safe],
        total_site_kw=round(float(base_load_kw) + float(np.sum(p_safe)), 2),
        switchboard_limit_kw=round(float(switchboard_limit_kw), 2),
        intervention_norm_kw=round(norm, 3),
        was_modified=norm > tol,
    )


def simulate_building_shield_episode(
    raw_hvac1_kw: list[float],
    raw_hvac2_kw: list[float],
    base_load_kw: list[float],
    t_out_c: list[float],
    q_sol_kw: list[float],
    q_int_kw: list[float],
    tariffs_dollar_kwh: list[float],
    t_init_c: float = 21.5,
    switchboard_limit_kw: float = 260.0,
    min_hvac_kw: tuple[float, float] = (0.0, 0.0),
    max_hvac_kw: tuple[float, float] = (90.0, 90.0),
    r_eff_c_per_kw: float = 1.35,
    c_eff_kwh_per_c: float = 42.0,
    solar_factor: float = 0.28,
    cop: float = 3.2,
    dt_h: float = 1.0,
) -> BuildingShieldEpisodeResult:
    """Simulate a 24h RL 2-chiller episode wrapped inside the convex QP breaker shield."""
    t_raw = float(t_init_c)
    t_safe = float(t_init_c)
    a = 1.0 - dt_h / (r_eff_c_per_kw * c_eff_kwh_per_c)
    b = -(dt_h * cop) / c_eff_kwh_per_c

    steps: list[BuildingShieldStepRecord] = []
    interventions = 0
    breaker_viol = 0
    tot_l2 = 0.0
    raw_cost = 0.0
    safe_cost = 0.0

    for k in range(len(raw_hvac1_kw)):
        r1, r2 = float(raw_hvac1_kw[k]), float(raw_hvac2_kw[k])
        base = float(base_load_kw[k])
        site_raw = base + r1 + r2
        if site_raw > switchboard_limit_kw + 1e-3:
            breaker_viol += 1

        res = project_safe_hvac_control(
            raw_hvac_kw=[r1, r2],
            min_hvac_kw=list(min_hvac_kw),
            max_hvac_kw=list(max_hvac_kw),
            base_load_kw=base,
            switchboard_limit_kw=switchboard_limit_kw,
        )
        s1, s2 = res.safe_hvac_kw if res.safe_hvac_kw else [0.0, 0.0]
        site_safe = base + s1 + s2

        w = (dt_h / c_eff_kwh_per_c) * (t_out_c[k] / r_eff_c_per_kw + solar_factor * q_sol_kw[k] + q_int_kw[k])
        # Scale total HVAC into single-zone proxy (0.16 fraction of whole-building plant)
        t_raw = float(a * t_raw + b * (0.16 * (r1 + r2)) + w)
        t_safe = float(a * t_safe + b * (0.16 * (s1 + s2)) + w)

        if res.was_modified:
            interventions += 1
        tot_l2 += res.intervention_norm_kw
        raw_cost += site_raw * float(tariffs_dollar_kwh[k]) * dt_h
        safe_cost += site_safe * float(tariffs_dollar_kwh[k]) * dt_h

        steps.append(
            BuildingShieldStepRecord(
                hour=k,
                raw_hvac1_kw=round(r1, 2),
                raw_hvac2_kw=round(r2, 2),
                safe_hvac1_kw=round(s1, 2),
                safe_hvac2_kw=round(s2, 2),
                total_site_raw_kw=round(site_raw, 2),
                total_site_safe_kw=round(site_safe, 2),
                zone_temp_raw_c=round(t_raw, 2),
                zone_temp_safe_c=round(t_safe, 2),
                intervention_norm_kw=round(res.intervention_norm_kw, 3),
                was_modified=res.was_modified,
            )
        )

    return BuildingShieldEpisodeResult(
        status="ok",
        total_hours=len(steps),
        interventions_count=interventions,
        breaker_violations_prevented=breaker_viol,
        max_safe_site_kw=round(max(s.total_site_safe_kw for s in steps), 2),
        max_raw_site_kw=round(max(s.total_site_raw_kw for s in steps), 2),
        switchboard_limit_kw=round(float(switchboard_limit_kw), 2),
        min_safe_temp_c=round(min(s.zone_temp_safe_c for s in steps), 2),
        max_safe_temp_c=round(max(s.zone_temp_safe_c for s in steps), 2),
        total_intervention_l2_kw=round(tot_l2, 2),
        raw_cost_dollar=round(raw_cost, 2),
        safe_cost_dollar=round(safe_cost, 2),
        steps=steps,
    )
