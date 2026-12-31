"""Volume 6 · Recipe 6.10: 3D Cost vs. Carbon vs. Equity/Resilience Pareto."""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from components.export_panel import render_export_bar  # noqa: E402
from components.sample_data import load_or_upload_csv  # noqa: E402
from components.scenario_compare import render_scenario_comparison  # noqa: E402
from components.ui_helpers import render_solver_status_banner  # noqa: E402
from infraopt.lifecycle.recipes.equity_carbon_pareto import (  # noqa: E402
    solve_cost_carbon_equity_pareto,
)

st.set_page_config(page_title="Vol 6 · 3D Equity Pareto", layout="wide")
st.title("Recipe 6.10: 3D Cost vs. Carbon vs. Equity/Resilience Pareto")

proj_df, raw_bytes = load_or_upload_csv(
    "v6_10_p", "vol06/equity_projects.csv", "Upload equity_projects.csv (optional)"
)
max_budget = st.sidebar.slider("Max Capital Budget (NZD)", 1_000_000.0, 4_500_000.0, 2_400_000.0, 100_000.0)
pop_size = st.sidebar.slider("Population Size", 30, 100, 50, 10)
n_gen = st.sidebar.slider("Generations", 15, 60, 25, 5)

if st.button("Run Optimization", type="primary", key="run_v6_10"):
    res = solve_cost_carbon_equity_pareto(proj_df, max_budget_nzd=max_budget, pop_size=pop_size, n_gen=n_gen, seed=42)
    st.session_state["res::v6_10"] = (res, raw_bytes)

if "res::v6_10" in st.session_state:
    res, inp = st.session_state["res::v6_10"]
    render_solver_status_banner(res.status)
    render_scenario_comparison(
        "v6_10",
        {
            "Knee CapEx (NZD)": res.knee_point.total_cost_nzd,
            "Knee Carbon (tCO2e)": res.knee_point.total_carbon_tco2e,
            "Knee Equity Score": res.knee_point.total_equity_score,
            "Pareto Solutions": float(res.pareto_count),
        },
    )
    front_df = pd.DataFrame(
        [
            {
                "cost_nzd": p.total_cost_nzd,
                "carbon_tco2e": p.total_carbon_tco2e,
                "equity_score": p.total_equity_score,
                "selected_ids": ", ".join(p.selected_project_ids),
            }
            for p in res.frontier
        ]
    )
    if not front_df.empty:
        fig = px.scatter_3d(
            front_df,
            x="cost_nzd",
            y="carbon_tco2e",
            z="equity_score",
            color="equity_score",
            hover_data=["selected_ids"],
            title="3D Infrastructure Pareto Front (Cost × Carbon × Equity)",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(front_df, use_container_width=True, hide_index=True)
    render_export_bar(
        "6.10",
        "Volume 6",
        inp,
        "pymoo-NSGA2",
        res.status,
        res.pareto_count > 0,
        {"pareto_count": res.pareto_count, "knee_cost_nzd": res.knee_point.total_cost_nzd},
        front_df,
    )
