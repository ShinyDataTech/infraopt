"""Tests verifying all 12 core Volume 6 lifecycle asset management & AI governance recipes."""

import json

import numpy as np
import pandas as pd
import pytest

from infraopt.lifecycle.recipes.active_surrogate import run_active_surrogate_optimization
from infraopt.lifecycle.recipes.asset_audit import audit_and_score_asset_register
from infraopt.lifecycle.recipes.cross_sector_budget import solve_cross_sector_capital_allocation
from infraopt.lifecycle.recipes.dig_once_bundling import solve_dig_once_bundling
from infraopt.lifecycle.recipes.drift_monitor import monitor_digital_twin_drift
from infraopt.lifecycle.recipes.equity_carbon_pareto import solve_cost_carbon_equity_pareto
from infraopt.lifecycle.recipes.governance_manifest import (
    build_governance_manifest,
    compute_bytes_sha256,
    export_manifest_json,
)
from infraopt.lifecycle.recipes.markov_deterioration import project_markov_and_voi
from infraopt.lifecycle.recipes.pdm_spares import solve_pdm_and_spares
from infraopt.lifecycle.recipes.run_brief_auditor import PolicyRequest, audit_policy_and_build_brief
from infraopt.lifecycle.recipes.warm_start_milp import benchmark_cold_vs_warm_knapsack
from infraopt.lifecycle.recipes.weibull_survival import fit_weibull_right_censored


def test_asset_audit_weibull_and_markov():
    reg = pd.DataFrame(
        [
            {"asset_id": "A1", "sector": "water", "install_year": 1975, "expected_life_yr": 55, "replacement_cost_dollar": 1_000_000.0, "condition_state": 5, "cof_score": 4.8},
            {"asset_id": "A2", "sector": "power", "install_year": 2015, "expected_life_yr": 45, "replacement_cost_dollar": 500_000.0, "condition_state": 2, "cof_score": 3.0},
        ]
    )
    rep = audit_and_score_asset_register(reg, current_year=2026)
    assert rep.passed is True
    assert rep.tier_counts["critical"] == 1

    hist = pd.DataFrame(
        {
            "age_yr": [15, 22, 28, 32, 36, 40, 44, 48, 52, 58, 20, 30],
            "failed": [0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0],
        }
    )
    weib = fit_weibull_right_censored(hist, max_forecast_age_yr=60)
    assert weib.shape_beta > 1.0
    assert weib.failure_mode == "wear_out"
    assert len(weib.conditional_fail_prob_by_age) == 60

    P = [
        [0.85, 0.15, 0.0, 0.0, 0.0],
        [0.0, 0.80, 0.20, 0.0, 0.0],
        [0.0, 0.0, 0.75, 0.25, 0.0],
        [0.0, 0.0, 0.0, 0.70, 0.30],
        [0.0, 0.0, 0.0, 0.0, 1.0],
    ]
    mk = project_markov_and_voi(
        initial_state_probs=[0.0, 0.5, 0.0, 0.5, 0.0],
        transition_matrix=P,
        state_annual_costs_dollar=[100.0, 500.0, 2000.0, 8000.0, 25000.0],
        action_costs_dollar={
            "defer": [0.0, 500.0, 2000.0, 15000.0, 40000.0],
            "renew": [8000.0, 8000.0, 8000.0, 8000.0, 8000.0],
        },
        inspection_cost_dollar=1500.0,
        horizon_years=5,
    )
    assert mk.value_of_information_dollar > 0.0
    assert mk.inspection_recommended is True


def test_cross_sector_dig_once_and_pdm_spares():
    projs = pd.DataFrame(
        [
            {"project_id": "R1", "sector": "transport", "capex_dollar": 500_000.0, "annual_risk_cost_dollar": 150_000.0, "deadline_year": None},
            {"project_id": "W1", "sector": "water", "capex_dollar": 600_000.0, "annual_risk_cost_dollar": 240_000.0, "deadline_year": 2},
            {"project_id": "P1", "sector": "power", "capex_dollar": 450_000.0, "annual_risk_cost_dollar": 180_000.0, "deadline_year": None},
        ]
    )
    cs = solve_cross_sector_capital_allocation(projs, annual_budget_dollar=700_000.0, horizon_years=5)
    assert cs.status.lower() == "optimal"
    assert any(item.project_id == "W1" and item.year <= 2 for item in cs.schedule)

    do_df = pd.DataFrame(
        [
            {"project_id": "W1", "corridor_id": "Harbor_Blvd", "sector": "water", "direct_cost_dollar": 200_000.0, "annual_risk_cost_dollar": 90_000.0},
            {"project_id": "R1", "corridor_id": "Harbor_Blvd", "sector": "transport", "direct_cost_dollar": 150_000.0, "annual_risk_cost_dollar": 70_000.0},
        ]
    )
    dig = solve_dig_once_bundling(do_df, {"Harbor_Blvd": 80_000.0}, annual_budget_dollar=500_000.0, horizon_years=4)
    assert dig.status.lower() == "optimal"
    assert dig.mobilization_savings_dollar == pytest.approx(80_000.0)

    assets = pd.DataFrame(
        [{"asset_id": "PUMP-A", "rul_mean_days": 90.0, "rul_std_days": 14.0, "planned_cost_dollar": 18_000.0, "failure_cost_dollar": 125_000.0, "early_loss_dollar_per_day": 140.0}]
    )
    skus = pd.DataFrame(
        [{"sku_id": "BRG-6208", "annual_failure_rate": 2.4, "lead_time_days": 45.0, "holding_cost_dollar_yr": 650.0, "stockout_penalty_dollar": 18_000.0}]
    )
    pdm = solve_pdm_and_spares(assets, skus)
    assert pdm.status == "optimal"
    assert pdm.spare_plans[0].optimal_stock_qty >= 1


def test_surrogate_warm_start_and_drift():
    def sphere(x: np.ndarray) -> float:
        return float(np.sum((x - np.array([0.3, 0.7])) ** 2))

    sur = run_active_surrogate_optimization(sphere, bounds=[(0.0, 1.0), (0.0, 1.0)], n_init=6, n_active_iters=6, seed=42)
    assert sur.status == "converged"
    assert sur.total_true_evaluations == 12
    assert sur.best_true_objective < 0.25

    costs = np.array([4.0, 5.0, 7.0, 3.0, 6.0, 8.0])
    vals = np.array([10.0, 12.0, 16.0, 7.0, 13.0, 19.0])
    ws = benchmark_cold_vs_warm_knapsack(costs, vals, budget=15.0, predicted_hint=np.array([1, 1, 0, 0, 1, 0]))
    assert ws.cold_status.lower() == "optimal"
    assert ws.warm_status.lower() == "optimal"
    assert ws.cold_objective == pytest.approx(ws.warm_objective)

    healthy = monitor_digital_twin_drift([10.1, 10.0, 9.9, 10.2, 10.0], [10.0] * 5, baseline_std_err=0.5)
    assert healthy.status == "healthy"
    assert healthy.safe_fallback_active is False

    drifted = monitor_digital_twin_drift([15.0, 15.2, 15.4, 15.6, 15.8], [10.0] * 5, baseline_std_err=0.5, ewma_drift_threshold=2.0)
    assert drifted.status == "fallback_triggered"
    assert drifted.safe_fallback_active is True


def test_equity_pareto_brief_and_manifest():
    projs = pd.DataFrame(
        [
            {"project_id": f"P{i}", "cost_dollar": 200_000.0 + 100_000.0 * i, "lifecycle_carbon_tco2e": 350.0 - 30.0 * i, "equity_resilience_score": 40.0 + 10.0 * i}
            for i in range(6)
        ]
    )
    res = solve_cost_carbon_equity_pareto(projs, max_budget_dollar=1_800_000.0, pop_size=30, n_gen=15, seed=42)
    assert res.status == "optimal_pareto"
    assert res.pareto_count >= 1
    assert res.knee_point.total_cost_dollar <= 1_800_000.1

    bad_policy = PolicyRequest(
        scenario_name="Over-constrained",
        annual_budget_dollar=1_000_000.0,
        min_sector_shares={"water": 0.6, "power": 0.5},
        mandatory_projects_cost_dollar=1_200_000.0,
    )
    audit = audit_policy_and_build_brief(bad_policy, "infeasible", 0.0, 0.0, [])
    assert audit.is_valid_pre_solve is False
    assert len(audit.blocking_errors) == 2

    payload = b"asset_id,cost\nA1,100\n"
    manifest = build_governance_manifest(
        recipe_id="6.12",
        volume="Volume 6",
        input_bytes=payload,
        solver_backend="highs",
        solver_status="optimal",
        feasibility_audit_passed=True,
        summary_kpis={"total_spend_dollar": 100.0},
        reviewer_name="Claire Sterling",
        decision="approved",
    )
    assert manifest.input_sha256 == compute_bytes_sha256(payload)
    assert manifest.sign_off.signed_at_utc is not None
    parsed = json.loads(export_manifest_json(manifest))
    assert parsed["manifest_id"] == manifest.manifest_id
