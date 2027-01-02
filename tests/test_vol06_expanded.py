"""Tests verifying all 12 extended Volume 6 recipes (6.1b–6.12b) on VRIA datasets."""

from pathlib import Path

import pandas as pd

from infraopt.lifecycle import (
    audit_policy_scenario_suite,
    benchmark_surrogate_vs_random_and_kappa,
    build_governance_manifest,
    compare_censored_vs_naive_weibull,
    compare_pareto_policies_and_budget_frontier,
    compare_register_quality_and_backlog,
    compare_siloed_vs_dig_once_and_budget_sweep,
    evaluate_ml_warmstart_pipeline,
    simulate_digital_twin_regimes_and_roc,
    sweep_cross_sector_budget_and_equity_floors,
    sweep_markov_voi_and_renewal_policy,
    sweep_pdm_uncertainty_and_spares_service,
    verify_manifest_integrity_and_portfolio_gate,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "datasets" / "vol06"


def test_6_1b_register_quality_and_backlog():
    df = pd.read_csv(DATA_DIR / "veridia_asset_register.csv")
    rep = compare_register_quality_and_backlog(df)
    assert rep.clean_audit.passed is True
    assert rep.dirty_audit.passed is False
    assert rep.records_recovered == 3
    assert len(rep.dirty_audit.duplicate_ids) == 1
    assert len(rep.dirty_audit.invalid_records) == 4
    assert len(rep.sector_backlog) == 4
    assert len(rep.renewal_wave_10yr) == 10


def test_6_2b_censored_vs_naive_weibull():
    df = pd.read_csv(DATA_DIR / "veridia_weibull_history.csv")
    rep = compare_censored_vs_naive_weibull(df, max_forecast_age_yr=65)
    assert len(rep.fleets) == 2
    for f in rep.fleets:
        assert f.censored_fit.shape_beta > 1.0
        assert f.mttf_bias_yr < 0.0  # failed-only underestimates true MTTF


def test_6_3b_markov_voi_and_policies():
    P = [
        [0.85, 0.15, 0.0, 0.0, 0.0],
        [0.0, 0.80, 0.20, 0.0, 0.0],
        [0.0, 0.0, 0.75, 0.25, 0.0],
        [0.0, 0.0, 0.0, 0.70, 0.30],
        [0.0, 0.0, 0.0, 0.0, 1.0],
    ]
    rep = sweep_markov_voi_and_renewal_policy(
        [0.0, 0.5, 0.0, 0.5, 0.0],
        P,
        [100.0, 500.0, 2000.0, 8000.0, 25000.0],
        {"defer": [0.0, 500.0, 2000.0, 15000.0, 40000.0], "renew": [8000.0] * 5},
    )
    assert len(rep.state_distribution_by_year) == 13
    assert len(rep.voi_uncertainty_sweep) == 9
    assert len(rep.renewal_policies) == 4


def test_6_4b_cross_sector_budget_and_equity():
    df = pd.read_csv(DATA_DIR / "veridia_cross_sector_projects.csv")
    rep = sweep_cross_sector_budget_and_equity_floors(df)
    assert rep.base_plan.status.lower() == "optimal"
    assert len(rep.budget_frontier) == 5
    assert len(rep.equity_floor_sweep) == 5


def test_6_5b_dig_once_vs_siloed():
    df = pd.read_csv(DATA_DIR / "veridia_dig_once_projects.csv")
    setups = {"Harbor_Blvd": 95_000.0, "Civic_Spine": 85_000.0, "Northridge_Ave": 70_000.0, "Westring_Rd": 60_000.0}
    rep = compare_siloed_vs_dig_once_and_budget_sweep(df, setups, annual_budget_dollar=1_200_000.0)
    assert rep.integrated_plan.status.lower() == "optimal"
    assert rep.net_savings_vs_siloed_dollar > 0.0
    assert len(rep.multiplier_sweep) == 4
    assert len(rep.budget_sweep) == 5


def test_6_6b_pdm_uncertainty_and_spares():
    assets = pd.read_csv(DATA_DIR / "veridia_pdm_assets.csv")
    skus = pd.read_csv(DATA_DIR / "veridia_critical_spares.csv")
    rep = sweep_pdm_uncertainty_and_spares_service(assets, skus)
    assert len(rep.uncertainty_sweep) == 6
    assert rep.uncertainty_sweep[-1].expected_intervention_cost_dollar > rep.uncertainty_sweep[0].expected_intervention_cost_dollar
    assert len(rep.service_frontier) == 6


def test_6_7b_surrogate_vs_random():
    rep = benchmark_surrogate_vs_random_and_kappa(n_init=6, n_active_iters=6, kappas=(0.5, 1.96))
    assert rep.active_result.total_true_evaluations == 12
    assert len(rep.kappa_sweep) == 2


def test_6_8b_warmstart_pipeline():
    df = pd.read_csv(DATA_DIR / "veridia_warmstart_projects.csv")
    rep = evaluate_ml_warmstart_pipeline(
        df["cost_k_dollar"].to_numpy(), df["value_k_dollar"].to_numpy(), n_train=14, n_test=4
    )
    assert rep.n_test == 4
    assert rep.optimal_match_rate_pct == 100.0


def test_6_9b_drift_regimes():
    df = pd.read_csv(DATA_DIR / "veridia_twin_telemetry.csv")
    rep = simulate_digital_twin_regimes_and_roc(df)
    by_name = {r.regime_name: r.result for r in rep.regimes}
    assert by_name["healthy"].status == "healthy"
    assert by_name["point_spike"].status == "warning"
    assert by_name["gradual_drift"].status == "fallback_triggered"
    assert by_name["stuck_sensor"].stuck_sensor_detected is True


def test_6_10b_equity_pareto_policies():
    df = pd.read_csv(DATA_DIR / "veridia_equity_projects.csv")
    rep = compare_pareto_policies_and_budget_frontier(df, budgets_dollar=(2_400_000.0, 3_600_000.0), pop_size=30, n_gen=15)
    assert len(rep.policy_comparison) == 4
    assert len(rep.budget_sweep) == 2


def test_6_11b_policy_suite_and_grounding():
    rep = audit_policy_scenario_suite()
    assert rep.valid_count == 2
    assert rep.blocked_count == 2
    assert rep.grounding_checks[0].passed is True
    assert rep.grounding_checks[1].hallucination_detected is True


def test_6_12b_manifest_integrity_and_gate():
    p1, p2, p3 = b"v2,ok", b"v4,drift", b"v5,bad"
    m1 = build_governance_manifest("2.12", "Volume 2", p1, "highs", "optimal", True, {"ok": 1}, "Claire Sterling", decision="approved")
    m2 = build_governance_manifest("4.12", "Volume 4", p2, "highs", "optimal", True, {"ok": 1}, "Claire Sterling", decision="approved", drift_fallback_active=True)
    m3 = build_governance_manifest("5.12", "Volume 5", p3, "highs", "optimal", True, {"ok": 1}, "Claire Sterling", decision="approved")
    rep = verify_manifest_integrity_and_portfolio_gate([(m1, p1), (m2, p2), (m3, b"TAMPERED")])
    assert rep.passed_count == 1
    assert rep.review_count == 1
    assert rep.tampered_count == 1
    assert rep.overall_release_decision == "BLOCKED"
