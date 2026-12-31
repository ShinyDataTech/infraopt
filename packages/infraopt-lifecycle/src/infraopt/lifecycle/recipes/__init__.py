"""Volume 6 lifecycle asset management and AI governance recipes."""

from infraopt.lifecycle.recipes.active_surrogate import (
    ActiveSurrogateResult,
    SurrogateIterationLog,
    run_active_surrogate_optimization,
)
from infraopt.lifecycle.recipes.asset_audit import (
    AssetRegisterAuditReport,
    AssetRiskSummary,
    audit_and_score_asset_register,
)
from infraopt.lifecycle.recipes.cross_sector_budget import (
    CapitalPlanItem,
    CrossSectorBudgetResult,
    solve_cross_sector_capital_allocation,
)
from infraopt.lifecycle.recipes.dig_once_bundling import (
    BundledProjectItem,
    DigOnceResult,
    solve_dig_once_bundling,
)
from infraopt.lifecycle.recipes.drift_monitor import DriftMonitorResult, monitor_digital_twin_drift
from infraopt.lifecycle.recipes.equity_carbon_pareto import (
    InfrastructurePortfolioProblem,
    PortfolioParetoPoint,
    TripleObjectiveParetoResult,
    solve_cost_carbon_equity_pareto,
)
from infraopt.lifecycle.recipes.governance_manifest import (
    GovernanceManifest,
    SignOffRecord,
    build_governance_manifest,
    compute_bytes_sha256,
    export_manifest_json,
)
from infraopt.lifecycle.recipes.markov_deterioration import (
    MarkovProjectionResult,
    project_markov_and_voi,
)
from infraopt.lifecycle.recipes.pdm_spares import (
    PdMInterventionResult,
    PdMSparesResult,
    SparePartPlan,
    optimize_critical_spares,
    optimize_pdm_intervention_window,
    solve_pdm_and_spares,
)
from infraopt.lifecycle.recipes.run_brief_auditor import (
    FormulationAuditReport,
    PolicyRequest,
    audit_policy_and_build_brief,
)
from infraopt.lifecycle.recipes.warm_start_milp import (
    WarmStartBenchmarkResult,
    benchmark_cold_vs_warm_knapsack,
    fit_binary_warm_starter,
)
from infraopt.lifecycle.recipes.weibull_survival import WeibullFitResult, fit_weibull_right_censored

__all__ = [
    "ActiveSurrogateResult",
    "AssetRegisterAuditReport",
    "AssetRiskSummary",
    "BundledProjectItem",
    "CapitalPlanItem",
    "CrossSectorBudgetResult",
    "DigOnceResult",
    "DriftMonitorResult",
    "FormulationAuditReport",
    "GovernanceManifest",
    "InfrastructurePortfolioProblem",
    "MarkovProjectionResult",
    "PdMInterventionResult",
    "PdMSparesResult",
    "PolicyRequest",
    "PortfolioParetoPoint",
    "SignOffRecord",
    "SparePartPlan",
    "SurrogateIterationLog",
    "TripleObjectiveParetoResult",
    "WarmStartBenchmarkResult",
    "WeibullFitResult",
    "audit_and_score_asset_register",
    "audit_policy_and_build_brief",
    "benchmark_cold_vs_warm_knapsack",
    "build_governance_manifest",
    "compute_bytes_sha256",
    "export_manifest_json",
    "fit_binary_warm_starter",
    "fit_weibull_right_censored",
    "monitor_digital_twin_drift",
    "optimize_critical_spares",
    "optimize_pdm_intervention_window",
    "project_markov_and_voi",
    "run_active_surrogate_optimization",
    "solve_cost_carbon_equity_pareto",
    "solve_cross_sector_capital_allocation",
    "solve_dig_once_bundling",
    "solve_pdm_and_spares",
]
