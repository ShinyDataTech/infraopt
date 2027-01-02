"""Recipes 4.7 & 4.7b: Solar + storage microgrid MPC vs. rule-based & islanding reserve curve."""

import numpy as np
from pydantic import BaseModel
from scipy.optimize import linprog


class MicrogridMPCResult(BaseModel):
    status: str
    total_net_cost_dollar: float
    total_import_kwh: float
    total_export_kwh: float
    self_consumption_pct: float
    min_soc_kwh: float
    soc_kwh: list[float]
    grid_import_kw: list[float]
    grid_export_kw: list[float]
    battery_charge_kw: list[float]
    battery_discharge_kw: list[float]


class MicrogridReservePoint(BaseModel):
    e_reserve_kwh: float
    total_net_cost_dollar: float
    total_import_kwh: float
    self_consumption_pct: float


class MicrogridMPCComparisonResult(BaseModel):
    mpc_perfect: MicrogridMPCResult
    mpc_noisy: MicrogridMPCResult
    rule_based_cost_dollar: float
    rule_based_import_kwh: float
    rule_based_soc_kwh: list[float]
    rule_based_grid_import_kw: list[float]
    savings_vs_rule_based_dollar: float
    savings_pct: float
    reserve_curve: list[MicrogridReservePoint]


def solve_microgrid_mpc_step(
    soc_init_kwh: float,
    load_forecast_kw: list[float],
    pv_forecast_kw: list[float],
    buy_tariff: list[float],
    sell_tariff: list[float],
    e_reserve_kwh: float = 40.0,
    e_max_kwh: float = 200.0,
    p_batt_max_kw: float = 80.0,
    eta_c: float = 0.95,
    eta_d: float = 0.95,
    deg_cost_dollar_kwh: float = 0.01,
    dt_h: float = 1.0,
) -> tuple[float, float, float, float]:
    """Solve one receding-horizon microgrid MPC step using SciPy HiGHS."""
    H = len(load_forecast_kw)
    deg = max(1e-5, float(deg_cost_dollar_kwh))
    net_load = np.asarray(load_forecast_kw, dtype=float) - np.asarray(pv_forecast_kw, dtype=float)
    c_buy = np.asarray(buy_tariff, dtype=float) * dt_h
    c_sell = -np.asarray(sell_tariff, dtype=float) * dt_h

    c = np.concatenate([c_buy, c_sell, np.full(H, deg * dt_h), np.full(H, deg * dt_h)])
    bounds = (
        [(0.0, None)] * H
        + [(0.0, None)] * H
        + [(0.0, p_batt_max_kw)] * H
        + [(0.0, p_batt_max_kw)] * H
    )

    eye_H = np.eye(H)
    A_eq = np.hstack([eye_H, -eye_H, -eye_H, eye_H])
    b_eq = net_load

    L = np.tril(np.ones((H, H))) * dt_h
    A_soc = np.hstack([np.zeros((H, H)), np.zeros((H, H)), L * eta_c, -L / eta_d])
    A_ub = np.vstack([A_soc, -A_soc])
    b_ub = np.concatenate(
        [
            np.full(H, e_max_kwh - soc_init_kwh),
            np.full(H, soc_init_kwh - e_reserve_kwh),
        ]
    )

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        return float(max(0.0, net_load[0])), float(max(0.0, -net_load[0])), 0.0, 0.0

    return float(res.x[0]), float(res.x[H]), float(res.x[2 * H]), float(res.x[3 * H])


def simulate_microgrid_mpc(
    soc_init_kwh: float,
    loads_kw: list[float],
    pv_kw: list[float],
    buy_tariffs: list[float],
    sell_tariffs: list[float],
    forecast_loads_kw: list[float] | None = None,
    forecast_pv_kw: list[float] | None = None,
    horizon: int = 24,
    **kwargs,
) -> MicrogridMPCResult:
    """Run a full closed-loop rolling-horizon solar + storage microgrid simulation."""
    f_loads = forecast_loads_kw if forecast_loads_kw is not None else loads_kw
    f_pv = forecast_pv_kw if forecast_pv_kw is not None else pv_kw

    soc = float(soc_init_kwh)
    soc_hist: list[float] = [round(soc, 2)]
    imp_hist: list[float] = []
    exp_hist: list[float] = []
    ch_hist: list[float] = []
    dis_hist: list[float] = []
    net_cost = 0.0
    dt_h = float(kwargs.get("dt_h", 1.0))
    eta_c = float(kwargs.get("eta_c", 0.95))
    eta_d = float(kwargs.get("eta_d", 0.95))
    e_reserve = float(kwargs.get("e_reserve_kwh", 40.0))
    e_max = float(kwargs.get("e_max_kwh", 200.0))

    for t in range(len(loads_kw)):
        end = min(t + horizon, len(loads_kw))
        # Current slot t uses measured load/PV; future slots use forecast
        l_win = [loads_kw[t]] + list(f_loads[t + 1 : end])
        pv_win = [pv_kw[t]] + list(f_pv[t + 1 : end])
        p_imp, p_exp, p_ch, p_dis = solve_microgrid_mpc_step(
            soc_init_kwh=soc,
            load_forecast_kw=l_win,
            pv_forecast_kw=pv_win,
            buy_tariff=buy_tariffs[t:end],
            sell_tariff=sell_tariffs[t:end],
            **kwargs,
        )
        imp_hist.append(round(p_imp, 2))
        exp_hist.append(round(p_exp, 2))
        ch_hist.append(round(p_ch, 2))
        dis_hist.append(round(p_dis, 2))
        net_cost += (buy_tariffs[t] * p_imp - sell_tariffs[t] * p_exp) * dt_h
        soc = max(e_reserve, min(e_max, soc + dt_h * (eta_c * p_ch - p_dis / eta_d)))
        soc_hist.append(round(soc, 2))

    tot_pv = sum(pv_kw) * dt_h
    tot_exp = sum(exp_hist) * dt_h
    self_cons = ((tot_pv - tot_exp) / tot_pv) * 100.0 if tot_pv > 0 else 0.0

    return MicrogridMPCResult(
        status="optimal",
        total_net_cost_dollar=round(net_cost, 2),
        total_import_kwh=round(sum(imp_hist) * dt_h, 1),
        total_export_kwh=round(tot_exp, 1),
        self_consumption_pct=round(self_cons, 1),
        min_soc_kwh=round(min(soc_hist), 2),
        soc_kwh=soc_hist,
        grid_import_kw=imp_hist,
        grid_export_kw=exp_hist,
        battery_charge_kw=ch_hist,
        battery_discharge_kw=dis_hist,
    )


def compare_microgrid_mpc_vs_rule_based(
    soc_init_kwh: float,
    actual_loads_kw: list[float],
    actual_pv_kw: list[float],
    buy_tariffs: list[float],
    sell_tariffs: list[float],
    forecast_loads_kw: list[float] | None = None,
    forecast_pv_kw: list[float] | None = None,
    horizon: int = 12,
    e_reserve_kwh: float = 40.0,
    e_max_kwh: float = 200.0,
    p_batt_max_kw: float = 80.0,
    eta_c: float = 0.95,
    eta_d: float = 0.95,
    deg_cost_dollar_kwh: float = 0.01,
    reserve_levels_kwh: tuple[float, ...] = (20.0, 40.0, 60.0, 80.0, 100.0),
    dt_h: float = 1.0,
) -> MicrogridMPCComparisonResult:
    """Compare Perfect MPC, Noisy-Forecast MPC, and Greedy Rule-Based Control + reserve sweep."""
    common_kw = dict(
        e_reserve_kwh=e_reserve_kwh,
        e_max_kwh=e_max_kwh,
        p_batt_max_kw=p_batt_max_kw,
        eta_c=eta_c,
        eta_d=eta_d,
        deg_cost_dollar_kwh=deg_cost_dollar_kwh,
        dt_h=dt_h,
    )
    mpc_perf = simulate_microgrid_mpc(
        soc_init_kwh, actual_loads_kw, actual_pv_kw, buy_tariffs, sell_tariffs,
        horizon=horizon, **common_kw,
    )
    mpc_noisy = simulate_microgrid_mpc(
        soc_init_kwh, actual_loads_kw, actual_pv_kw, buy_tariffs, sell_tariffs,
        forecast_loads_kw=forecast_loads_kw or actual_loads_kw,
        forecast_pv_kw=forecast_pv_kw or actual_pv_kw,
        horizon=horizon, **common_kw,
    )

    # Greedy self-consumption rule-based controller: charge surplus PV, discharge deficits
    soc = float(soc_init_kwh)
    rb_soc = [round(soc, 2)]
    rb_imp: list[float] = []
    rb_cost = 0.0
    for t in range(len(actual_loads_kw)):
        net = actual_loads_kw[t] - actual_pv_kw[t]
        if net < 0:
            surplus = -net
            headroom = max(0.0, (e_max_kwh - soc) / (eta_c * dt_h))
            p_ch = min(surplus, p_batt_max_kw, headroom)
            p_exp = surplus - p_ch
            p_imp = 0.0
            soc += eta_c * p_ch * dt_h
        else:
            avail = max(0.0, (soc - e_reserve_kwh) * eta_d / dt_h)
            p_dis = min(net, p_batt_max_kw, avail)
            p_imp = net - p_dis
            p_exp = 0.0
            soc -= (p_dis / eta_d) * dt_h
        rb_imp.append(round(p_imp, 2))
        rb_soc.append(round(soc, 2))
        rb_cost += (buy_tariffs[t] * p_imp - sell_tariffs[t] * p_exp) * dt_h

    sav = rb_cost - mpc_perf.total_net_cost_dollar
    sav_pct = (sav / rb_cost * 100.0) if rb_cost > 0 else 0.0

    res_curve: list[MicrogridReservePoint] = []
    for r_kwh in reserve_levels_kwh:
        kw = dict(common_kw)
        kw["e_reserve_kwh"] = float(r_kwh)
        sim = simulate_microgrid_mpc(
            max(soc_init_kwh, float(r_kwh)),
            actual_loads_kw,
            actual_pv_kw,
            buy_tariffs,
            sell_tariffs,
            horizon=horizon,
            **kw,
        )
        res_curve.append(
            MicrogridReservePoint(
                e_reserve_kwh=round(float(r_kwh), 1),
                total_net_cost_dollar=sim.total_net_cost_dollar,
                total_import_kwh=sim.total_import_kwh,
                self_consumption_pct=sim.self_consumption_pct,
            )
        )

    return MicrogridMPCComparisonResult(
        mpc_perfect=mpc_perf,
        mpc_noisy=mpc_noisy,
        rule_based_cost_dollar=round(rb_cost, 2),
        rule_based_import_kwh=round(sum(rb_imp) * dt_h, 1),
        rule_based_soc_kwh=rb_soc,
        rule_based_grid_import_kw=rb_imp,
        savings_vs_rule_based_dollar=round(sav, 2),
        savings_pct=round(sav_pct, 1),
        reserve_curve=res_curve,
    )
