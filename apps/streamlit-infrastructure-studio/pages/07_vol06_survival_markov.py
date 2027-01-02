"""Volume 6 · Recipes 6.2, 6.2b, 6.3 & 6.3b: Weibull Survival & Markov Deterioration VoI."""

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
from infraopt.lifecycle.recipes.markov_deterioration import (  # noqa: E402
    project_markov_and_voi,
    sweep_markov_voi_and_renewal_policy,
)
from infraopt.lifecycle.recipes.weibull_survival import (  # noqa: E402
    compare_censored_vs_naive_weibull,
    fit_weibull_right_censored,
)

st.set_page_config(page_title="Vol 6 · Survival & Markov", layout="wide")
st.title("Recipes 6.2–6.3b: Weibull Survival & Markov Deterioration VoI")

DEFAULT_P = [
    [0.85, 0.15, 0.0, 0.0, 0.0],
    [0.0, 0.80, 0.20, 0.0, 0.0],
    [0.0, 0.0, 0.75, 0.25, 0.0],
    [0.0, 0.0, 0.0, 0.70, 0.30],
    [0.0, 0.0, 0.0, 0.0, 1.0],
]

tab1, tab2, tab3, tab4 = st.tabs([
    "6.2 Weibull MLE",
    "6.2b Censoring Bias & Fleets",
    "6.3 Markov & VoI",
    "6.3b VoI Bell Curve & Policies",
])

with tab1:
    hist_df, hb = load_or_upload_csv(
        "v6_2_h", "vol06/veridia_weibull_history.csv", "Upload failure history CSV (optional)"
    )
    max_age = st.slider("Max Forecast Age (yr)", 30, 100, 70, 5, key="v6_2_age")
    if st.button("Run Optimization", type="primary", key="run_v6_2"):
        sub = hist_df[hist_df["fleet_id"] == "cast_iron_mains"] if "fleet_id" in hist_df.columns else hist_df
        res = fit_weibull_right_censored(sub, max_forecast_age_yr=max_age)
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
    hist2_df, hb2 = load_or_upload_csv(
        "v6_2b_h", "vol06/veridia_weibull_history.csv", "Multi-fleet Weibull CSV"
    )
    if st.button("Run Optimization", type="primary", key="run_v6_2b"):
        rep = compare_censored_vs_naive_weibull(hist2_df, max_forecast_age_yr=65)
        st.session_state["res::v6_2b"] = (rep, hb2)
    if "res::v6_2b" in st.session_state:
        rep, inp = st.session_state["res::v6_2b"]
        render_solver_status_banner("ok")
        rows = [
            {
                "fleet_id": f.fleet_id,
                "n_total": f.n_total,
                "n_censored": f.n_censored,
                "censored_mttf_yr": f.censored_fit.mttf_yr,
                "naive_mttf_yr": f.naive_failed_only_fit.mttf_yr,
                "mttf_bias_yr": f.mttf_bias_yr,
                "mttf_bias_pct": f.mttf_bias_pct,
            }
            for f in rep.fleets
        ]
        summary_df = pd.DataFrame(rows)
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
        plot_rows = []
        for f in rep.fleets:
            for age, val in f.survival_curve_censored.items():
                plot_rows.append({"age_yr": age, "survival": val, "curve": f"{f.fleet_id} (Censored)"})
            for age, val in f.survival_curve_naive.items():
                plot_rows.append({"age_yr": age, "survival": val, "curve": f"{f.fleet_id} (Naive)"})
        st.plotly_chart(px.line(pd.DataFrame(plot_rows), x="age_yr", y="survival", color="curve", title="Survival Curves: Right-Censored vs. Failed-Only Bias"), use_container_width=True)
        render_export_bar("6.2b", "Volume 6", inp, "scipy-L-BFGS-B", "ok", True, {"fleets": len(rep.fleets)}, summary_df)

with tab3:
    insp_cost = st.slider("Inspection Cost ($)", 500.0, 10_000.0, 2_500.0, 250.0, key="v6_3_ic")
    horizon = st.slider("Projection Horizon (yr)", 5, 25, 10, 1, key="v6_3_h")
    if st.button("Run Optimization", type="primary", key="run_v6_3"):
        res = project_markov_and_voi(
            initial_state_probs=[0.0, 0.5, 0.0, 0.5, 0.0],
            transition_matrix=DEFAULT_P,
            state_annual_costs_dollar=[100.0, 500.0, 2000.0, 8000.0, 25000.0],
            action_costs_dollar={
                "defer": [0.0, 500.0, 2000.0, 15000.0, 40000.0],
                "renew": [8000.0] * 5,
            },
            inspection_cost_dollar=insp_cost,
            horizon_years=horizon,
        )
        st.session_state["res::v6_3"] = (res, json.dumps({"P": DEFAULT_P, "insp_cost": insp_cost, "h": horizon}).encode("utf-8"))
    if "res::v6_3" in st.session_state:
        res, inp = st.session_state["res::v6_3"]
        render_solver_status_banner(res.status)
        render_scenario_comparison(
            "v6_3",
            {
                "Expected State (Yr T)": res.expected_state_by_year[-1],
                "Deferral Cost ($)": res.cumulative_deferral_cost_dollar,
                "VoI ($)": res.value_of_information_dollar,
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
                "expected_annual_cost_dollar": res.expected_annual_cost_dollar,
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
            {"value_of_information_dollar": res.value_of_information_dollar, "inspection_recommended": res.inspection_recommended},
            proj_df,
        )

with tab4:
    if st.button("Run Optimization", type="primary", key="run_v6_3b"):
        rep = sweep_markov_voi_and_renewal_policy(
            initial_state_probs=[0.0, 0.5, 0.0, 0.5, 0.0],
            transition_matrix=DEFAULT_P,
            state_annual_costs_dollar=[100.0, 500.0, 2000.0, 8000.0, 25000.0],
            action_costs_dollar={"defer": [0.0, 500.0, 2000.0, 15000.0, 40000.0], "renew": [8000.0] * 5},
            inspection_cost_dollar=2_500.0,
            renew_cost_dollar=8_000.0,
            horizon_years=12,
        )
        st.session_state["res::v6_3b"] = (rep, json.dumps({"P": DEFAULT_P}).encode("utf-8"))
    if "res::v6_3b" in st.session_state:
        rep, inp = st.session_state["res::v6_3b"]
        render_solver_status_banner("ok")
        voi_df = pd.DataFrame([p.model_dump() for p in rep.voi_uncertainty_sweep])
        pol_df = pd.DataFrame([p.model_dump() for p in rep.renewal_policies])
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(px.line(voi_df, x="prob_poor", y="value_of_information_dollar", markers=True, title="VoI Bell Curve vs. Prior Probability of Poor State ($)"), use_container_width=True)
        with c2:
            st.plotly_chart(px.bar(pol_df, x="policy_name", y="cumulative_cost_dollar", color="policy_name", title="12-Year Cumulative Cost by Renewal Trigger ($)"), use_container_width=True)
        st.dataframe(pol_df, use_container_width=True, hide_index=True)
        render_export_bar("6.3b", "Volume 6", inp, "numpy-markov", "ok", True, {"peak_voi_dollar": float(voi_df["value_of_information_dollar"].max())}, pol_df)
