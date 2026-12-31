"""Tests covering expanded Volume 1 recipes (Chapters 1-14)."""

import json
from pathlib import Path

import pandas as pd
import pytest

from infraopt.recipes.bellman_dp import compare_mpc_under_forecast_error, solve_asset_renewal_dp
from infraopt.recipes.blending import (
    solve_elastic_mix_blending,
    solve_mix_blending,
    sweep_carbon_abatement_curve,
)
from infraopt.recipes.capital_rationing import (
    budget_sweep_capital_rationing,
    greedy_baseline_capital_rationing,
    solve_capital_rationing,
)
from infraopt.recipes.conic_truss_socp import (
    demo_nonconvex_multistart,
    solve_convex_socp_pipe_network,
)
from infraopt.recipes.crew_dispatch_lp import solve_quarry_dispatch
from infraopt.recipes.feasibility_audit import (
    audit_capital_rationing_solution,
    audit_mix_blending_solution,
    create_core_governance_manifest,
)
from infraopt.recipes.max_flow_shortest_path import (
    solve_max_flow_min_cut,
    solve_time_expanded_transfer,
)
from infraopt.recipes.pareto_nsga2 import (
    solve_epsilon_constraint_slab,
    solve_tri_objective_corridor_pareto,
)
from infraopt.recipes.pwl_curve import (
    evaluate_pwl_approximation_error,
    solve_tiered_tariff_disjunctive,
)
from infraopt.recipes.scenario_runner import run_mix_blending_tornado
from infraopt.recipes.solver_benchmark import benchmark_modeling_apis
from infraopt.recipes.stochastic_sizing import solve_cvar_stochastic_capacity
from infraopt.recipes.surrogate_opt import run_surrogate_assisted_optimization
from infraopt.recipes.unit_commitment_milp import solve_pump_unit_commitment
from infraopt.schemas.portfolio import PortfolioProblem

DATA_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "datasets" / "vol01"


def test_ch01_expanded_portfolio_greedy_vs_milp_and_audit():
    raw = (DATA_DIR / "capital_portfolio_expanded.json").read_bytes()
    prob = PortfolioProblem(**json.loads(raw))
    milp_res = solve_capital_rationing(prob)
    greedy_res = greedy_baseline_capital_rationing(prob)
    assert milp_res.status == "optimal"
    assert milp_res.objective_value >= greedy_res.objective_value
    sweep = budget_sweep_capital_rationing(prob, multipliers=[0.8, 1.0, 1.2])
    assert len(sweep) == 3

    audit = audit_capital_rationing_solution(prob, milp_res)
    assert audit.passed is True
    man = create_core_governance_manifest(
        "1.1", raw, milp_res.solver_backend, milp_res.status, audit, {"obj": milp_res.objective_value}
    )
    assert len(man.input_sha256) == 64


def test_ch03_solver_benchmark_parity():
    res = benchmark_modeling_apis(n_items=15, budget_ratio=0.55, seed=7)
    assert len(res.entries) == 4
    assert res.all_objectives_match is True


def test_ch04_elastic_blending_sweep_tornado_and_quarry():
    mats = pd.read_csv(DATA_DIR / "mix_materials.csv")
    specs = pd.read_csv(DATA_DIR / "mix_specs.csv")
    diag = solve_elastic_mix_blending(mats, specs, max_carbon_kg_m3=50.0)
    assert diag.status == "diagnosed"
    assert diag.min_carbon_violation_kg_m3 > 0.0

    sweep = sweep_carbon_abatement_curve(mats, specs, carbon_caps=[180.0, 220.0, 260.0])
    assert len(sweep) == 3
    assert all(r["status"].lower() == "optimal" for r in sweep)

    mix_res = solve_mix_blending(mats, specs, max_carbon_kg_m3=220.0)
    audit = audit_mix_blending_solution(mats, specs, mix_res, max_carbon_kg_m3=220.0)
    assert audit.passed is True

    torn = run_mix_blending_tornado(mats, specs, base_carbon_cap=220.0, perturbation_pct=0.15)
    assert len(torn.rows) == 5

    q_res = solve_quarry_dispatch(
        pd.read_csv(DATA_DIR / "quarry_supply.csv"),
        pd.read_csv(DATA_DIR / "project_demands.csv"),
        pd.read_csv(DATA_DIR / "quarry_haul_costs.csv"),
    )
    assert q_res.status.lower() == "optimal"
    assert q_res.total_cost_dollar > 0.0


def test_ch05_max_flow_and_time_expanded():
    mf = solve_max_flow_min_cut(pd.read_csv(DATA_DIR / "water_corridor_network.csv"), "SRC", "SNK")
    assert mf.max_flow == pytest.approx(145.0, abs=1e-2)
    assert len(mf.min_cut_edges) >= 1

    te = solve_time_expanded_transfer(pd.read_csv(DATA_DIR / "time_expanded_transfers.csv"))
    assert te.status.lower() == "optimal"
    assert len(te.transfer_ml) == 4


def test_ch06_pump_unit_commitment():
    units = pd.read_csv(DATA_DIR / "pump_units_schedule.csv")
    dem = [60.0, 80.0, 140.0, 180.0, 150.0, 90.0]
    tar = [0.10, 0.12, 0.25, 0.38, 0.28, 0.15]
    uc = solve_pump_unit_commitment(units, dem, tar, use_symmetry_breaking=True, use_tight_big_m=True)
    assert uc.status.lower() == "optimal"
    assert uc.total_cost_dollar >= uc.lp_relaxation_bound - 1e-2


def test_ch07_tiered_tariff_and_pwl_error():
    tiers = pd.read_csv(DATA_DIR / "tiered_tariff_blocks.csv")
    res = solve_tiered_tariff_disjunctive(tiers, [0.0, 50.0, 110.0, 145.0])
    assert res.status.lower() == "optimal"
    assert res.hourly_mode[0] == "OFF"
    errs = evaluate_pwl_approximation_error([3, 5, 9, 17])
    assert errs[-1]["max_error_kw"] < errs[0]["max_error_kw"]


def test_ch08_convex_socp_and_multistart():
    pipes = pd.read_csv(DATA_DIR / "reservoir_network_nlp.csv")
    socp = solve_convex_socp_pipe_network(pipes)
    assert socp.status == "optimal"
    assert socp.is_dcp is True

    ms = demo_nonconvex_multistart(n_starts=10, seed=42)
    assert ms.n_distinct_optima >= 2
    assert ms.best_cost < ms.worst_local_cost


def test_ch09_bellman_dp_and_mpc_noise():
    states = pd.read_csv(DATA_DIR / "dp_asset_renewal_states.csv")
    dp = solve_asset_renewal_dp(states, horizon_years=8, discount_rate=0.05, start_state=2)
    assert len(dp.simulated_actions) == 8
    assert dp.simulated_total_pv_cost > 0.0

    df48 = pd.read_csv(DATA_DIR / "storage_tariff_48h.csv").head(16)
    cmp_res = compare_mpc_under_forecast_error(
        soc_init_kwh=60.0,
        true_prices=df48["price_dollar_kwh"].tolist(),
        loads_kw=df48["load_kw"].tolist(),
        noise_levels=[0.0, 0.25],
        horizon=6,
    )
    assert len(cmp_res.rows) == 2


def test_ch10_epsilon_and_tri_objective_pareto():
    ep = solve_epsilon_constraint_slab(n_points=8)
    assert ep.point_count >= 5

    tri = solve_tri_objective_corridor_pareto(pop_size=40, n_gen=20, seed=42)
    assert tri.pareto_count >= 5
    assert 0 <= tri.topsis_index < tri.pareto_count


def test_ch11_cvar_stochastic_sizing():
    scens = pd.read_csv(DATA_DIR / "stormwater_rainfall_scenarios.csv")
    res = solve_cvar_stochastic_capacity(scens, alpha=0.90, risk_weight=0.5)
    assert res.status.lower() == "optimal"
    assert res.cvar_cost >= res.expected_total_cost - 1e-2
    assert res.evpi >= 0.0


def test_ch12_surrogate_opt_with_shield():
    res = run_surrogate_assisted_optimization(n_init=6, n_infill=4, seed=42)
    assert len(res.sample_x) == 10
    assert abs(res.predicted_opt_x - res.true_opt_x) < 0.12
    assert res.shield_check.status in {"pass_through", "projected"}
