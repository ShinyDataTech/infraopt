"""Volume 1 foundational optimization recipes."""

from infraopt.recipes.bellman_dp import (
    BellmanDPResult,
    MPCVsForecastErrorResult,
    compare_mpc_under_forecast_error,
    solve_asset_renewal_dp,
)
from infraopt.recipes.blending import (
    ElasticBlendDiagnostics,
    MixBlendResult,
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
    ConicSizingResult,
    MultiStartComparisonResult,
    demo_nonconvex_multistart,
    solve_convex_socp_pipe_network,
)
from infraopt.recipes.crew_dispatch_lp import QuarryDispatchResult, solve_quarry_dispatch
from infraopt.recipes.facility_location import FacilityLocationResult, solve_facility_location
from infraopt.recipes.feasibility_audit import (
    ConstraintCheck,
    CoreGovernanceManifest,
    FeasibilityAuditReport,
    audit_capital_rationing_solution,
    audit_mix_blending_solution,
    create_core_governance_manifest,
)
from infraopt.recipes.max_flow_shortest_path import (
    MaxFlowResilienceResult,
    TimeExpandedFlowResult,
    solve_max_flow_min_cut,
    solve_time_expanded_transfer,
)
from infraopt.recipes.network_flow import MinCostFlowResult, solve_min_cost_flow
from infraopt.recipes.pareto_nsga2 import (
    CorridorTriObjectiveProblem,
    EpsilonParetoResult,
    ParetoDesignResult,
    SlabTradeOffProblem,
    TriObjectiveParetoResult,
    solve_cost_carbon_pareto,
    solve_epsilon_constraint_slab,
    solve_tri_objective_corridor_pareto,
)
from infraopt.recipes.pipe_sizing_nlp import PipeSizingResult, solve_continuous_pipe_sizing
from infraopt.recipes.pwl_curve import (
    PWLPumpResult,
    TieredTariffResult,
    evaluate_pwl_approximation_error,
    solve_pwl_pump_schedule,
    solve_tiered_tariff_disjunctive,
)
from infraopt.recipes.safe_ai_shield import ShieldResult, project_safe_action
from infraopt.recipes.scenario_runner import (
    ScenarioDeltaRow,
    TornadoSensitivityResult,
    run_mix_blending_tornado,
)
from infraopt.recipes.solver_benchmark import (
    BenchmarkEntry,
    SolverBenchmarkResult,
    benchmark_modeling_apis,
)
from infraopt.recipes.stochastic_sizing import (
    CVaRSizingResult,
    StochasticSizingResult,
    solve_cvar_stochastic_capacity,
    solve_stochastic_capacity,
)
from infraopt.recipes.storage_mpc import MPCResult, simulate_storage_mpc, solve_storage_mpc_step
from infraopt.recipes.surrogate_opt import (
    SurrogateOptResult,
    run_surrogate_assisted_optimization,
)
from infraopt.recipes.unit_commitment_milp import (
    UnitCommitmentResult,
    solve_pump_unit_commitment,
)

__all__ = [
    "BellmanDPResult",
    "BenchmarkEntry",
    "CVaRSizingResult",
    "ConicSizingResult",
    "ConstraintCheck",
    "CoreGovernanceManifest",
    "CorridorTriObjectiveProblem",
    "ElasticBlendDiagnostics",
    "EpsilonParetoResult",
    "FacilityLocationResult",
    "FeasibilityAuditReport",
    "MPCResult",
    "MPCVsForecastErrorResult",
    "MaxFlowResilienceResult",
    "MinCostFlowResult",
    "MixBlendResult",
    "MultiStartComparisonResult",
    "PWLPumpResult",
    "ParetoDesignResult",
    "PipeSizingResult",
    "QuarryDispatchResult",
    "ScenarioDeltaRow",
    "ShieldResult",
    "SlabTradeOffProblem",
    "SolverBenchmarkResult",
    "StochasticSizingResult",
    "SurrogateOptResult",
    "TieredTariffResult",
    "TimeExpandedFlowResult",
    "TornadoSensitivityResult",
    "TriObjectiveParetoResult",
    "UnitCommitmentResult",
    "audit_capital_rationing_solution",
    "audit_mix_blending_solution",
    "benchmark_modeling_apis",
    "budget_sweep_capital_rationing",
    "compare_mpc_under_forecast_error",
    "create_core_governance_manifest",
    "demo_nonconvex_multistart",
    "evaluate_pwl_approximation_error",
    "greedy_baseline_capital_rationing",
    "project_safe_action",
    "run_mix_blending_tornado",
    "run_surrogate_assisted_optimization",
    "simulate_storage_mpc",
    "solve_asset_renewal_dp",
    "solve_capital_rationing",
    "solve_continuous_pipe_sizing",
    "solve_convex_socp_pipe_network",
    "solve_cost_carbon_pareto",
    "solve_cvar_stochastic_capacity",
    "solve_elastic_mix_blending",
    "solve_epsilon_constraint_slab",
    "solve_facility_location",
    "solve_max_flow_min_cut",
    "solve_min_cost_flow",
    "solve_mix_blending",
    "solve_pump_unit_commitment",
    "solve_pwl_pump_schedule",
    "solve_quarry_dispatch",
    "solve_stochastic_capacity",
    "solve_storage_mpc_step",
    "solve_tiered_tariff_disjunctive",
    "solve_time_expanded_transfer",
    "solve_tri_objective_corridor_pareto",
    "sweep_carbon_abatement_curve",
]
