"""Volume 6 · Recipes 6.2 & 6.3: Weibull Survival Analysis & Markov VoI."""

import json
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
from infraopt.lifecycle.recipes.markov_deterioration import project_markov_and_voi  # noqa: E402
from infraopt.lifecycle.recipes.weibull_survival import fit_weibull_right_censored  # noqa: E402

st.set_page_config(page_title="Vol 6 · Survival & Markov", layout="wide")
st.title("Recipes 6.2 & 6.3: Weibull Survival & Markov Deterioration VoI")

tab1, tab2 = st.tabs(["6.2 Weibull Survival MLE", "6.3 Markov Condition & VoI"])

with tab1:
    hist_df, hb = load_or_upload_csv(
        "v6_2_h", "vol06/weibull_history.csv", "Upload failure history CSV (optional)"
    )
    max_age = st.slider("Max Forecast Age (yr)", 30, 100, 70, 5, key="v6_2_age")
    if st.button("Run Optimization", type="primary", key="run_v6_2"):
        res = fit_weibull_right_censored(hist_df, max_forecast_age_yr=max_age)
        st.session_state["res::v6_2"] = (res, hb)
    if "res::v6_2" in st.session_state:
        res, inp = st.session_state["res::v6_2"]
        render_solver_status_banner(res.status)
        render_scenario_comparison(
            "v6_2",
            {"Shape beta": res.shape_beta, "Scale eta (yr)": res.scale_eta_yr, "MTTF (yr)": res.mttf_yr},
        )
        curve_df = pd.DataFrame(
            [{"age_yr": k, "annual_fail_prob": v} for k, v in res.conditional_fail_prob_by_age.items()]
        )
        st.plotly_chart(
            px.line(curve_df, x="age_yr", y="annual_fail_prob", title=f"Conditional Annual Failure Probability ({res.failure_mode})"),
            use_container_width=True,
        )
        render_export_bar(
            "6.2",
            "Volume 6",
            inp,
            "scipy-L-BFGS-B",
            res.status,
            True,
            {"shape_beta": res.shape_beta, "scale_eta_yr": res.scale_eta_yr, "mttf_yr": res.mttf_yr, "failure_mode": res.failure_mode},
            curve_df,
        )

with tab2:
    insp_cost = st.slider("Inspection Cost (NZD)", 500.0, 10_000.0, 2_500.0, 250.0, key="v6_3_ic")
    horizon = st.slider("Projection Horizon (yr)", 5, 25, 10, 1, key="v6_3_h")
    P = [
        [0.85, 0.15, 0.0, 0.0, 0.0],
        [0.0, 0.80, 0.20, 0.0, 0.0],
        [0.0, 0.0, 0.75, 0.25, 0.0],
        [0.0, 0.0, 0.0, 0.70, 0.30],
        [0.0, 0.0, 0.0, 0.0, 1.0],
    ]
    if st.button("Run Optimization", type="primary", key="run_v6_3"):
        res = project_markov_and_voi(
            initial_state_probs=[0.0, 0.5, 0.0, 0.5, 0.0],
            transition_matrix=P,
            state_annual_costs_nzd=[100.0, 500.0, 2000.0, 8000.0, 25000.0],
            action_costs_nzd={
                "defer": [0.0, 500.0, 2000.0, 15000.0, 40000.0],
                "renew": [8000.0, 8000.0, 8000.0, 8000.0, 8000.0],
            },
            inspection_cost_nzd=insp_cost,
            horizon_years=horizon,
        )
        st.session_state["res::v6_3"] = (res, json.dumps({"P": P, "insp_cost": insp_cost, "h": horizon}).encode("utf-8"))
    if "res::v6_3" in st.session_state:
        res, inp = st.session_state["res::v6_3"]
        render_solver_status_banner(res.status)
        render_scenario_comparison(
            "v6_3",
            {
                "Expected State (Yr T)": res.expected_state_by_year[-1],
                "Deferral Cost (NZD)": res.cumulative_deferral_cost_nzd,
                "VoI (NZD)": res.value_of_information_nzd,
            },
        )
        if res.inspection_recommended:
            st.success("Recommendation: **INSPECT** (VoI exceeds inspection cost).")
        else:
            st.info("Recommendation: **DEFER INSPECTION** (inspection cost exceeds VoI).")
        proj_df = pd.DataFrame(
            {
                "year": list(range(1, res.horizon_years + 1)),
                "expected_state": res.expected_state_by_year,
                "prob_poor_plus": res.prob_poor_or_worse_by_year,
                "expected_annual_cost_nzd": res.expected_annual_cost_nzd,
            }
        )
        st.plotly_chart(px.line(proj_df, x="year", y="prob_poor_plus", title="Probability of Poor/Failed State Over Time"), use_container_width=True)
        render_export_bar(
            "6.3",
            "Volume 6",
            inp,
            "numpy-markov",
            res.status,
            True,
            {"value_of_information_nzd": res.value_of_information_nzd, "inspection_recommended": res.inspection_recommended},
            proj_df,
        )
