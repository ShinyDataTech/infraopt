"""Reusable Streamlit solver status and sidebar configuration helpers."""

import streamlit as st

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible


def render_solver_status_banner(
    status: str,
    fallback_triggered: bool = False,
    label: str = "Solver Status",
) -> None:
    """Display normalized solver status using explicit success/warning/error banners."""
    low = status.lower()
    if low in {"optimal", "optimal_pareto", "converged", "calibrated", "healthy", "ok", "pass_through"}:
        st.success(f"{label}: `{status}`")
    elif is_optimal_or_feasible(low) or low in {
        "feasible",
        "feasible_local_opt",
        "projected",
        "warning",
        "maxtimelimit",
    }:
        st.warning(f"{label}: `{status}`")
    else:
        st.error(f"{label}: `{status}`")

    if fallback_triggered:
        st.warning("Requested solver unavailable in this environment; ran with HiGHS fallback.")


def render_solver_config_sidebar(key_prefix: str) -> SolverConfig:
    """Render standardized Solver Settings controls inside the sidebar."""
    with st.sidebar.expander("Solver Settings", expanded=False):
        backend = st.selectbox(
            "Backend",
            options=["highs", "cbc", "scip", "gurobi", "cplex"],
            index=0,
            key=f"{key_prefix}_backend",
        )
        time_limit_s = st.slider(
            "Time Limit (s)",
            min_value=5.0,
            max_value=120.0,
            value=30.0,
            step=5.0,
            key=f"{key_prefix}_tlim",
        )
        mip_gap_pct = st.slider(
            "MIP Gap Tolerance (%)",
            min_value=0.0,
            max_value=5.0,
            value=1.0,
            step=0.25,
            key=f"{key_prefix}_gap",
        )
    return SolverConfig(
        backend=backend,
        time_limit_s=time_limit_s,
        mip_rel_gap=mip_gap_pct / 100.0,
        fallback_to_highs=True,
    )
