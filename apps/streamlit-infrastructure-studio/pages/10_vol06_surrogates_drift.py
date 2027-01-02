"""Volume 6 · Recipes 6.7–6.9b: GPR Surrogate, Warm-Start MILP & Drift Monitor."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from components.export_panel import render_export_bar  # noqa: E402
from components.sample_data import load_or_upload_csv  # noqa: E402
from components.scenario_compare import render_scenario_comparison  # noqa: E402
from components.ui_helpers import render_solver_status_banner  # noqa: E402
from infraopt.lifecycle.recipes.active_surrogate import (  # noqa: E402
    benchmark_surrogate_vs_random_and_kappa,
    default_engineering_simulator,
    run_active_surrogate_optimization,
)
from infraopt.lifecycle.recipes.drift_monitor import (  # noqa: E402
    monitor_digital_twin_drift,
    simulate_digital_twin_regimes_and_roc,
)
from infraopt.lifecycle.recipes.warm_start_milp import (  # noqa: E402
    benchmark_cold_vs_warm_knapsack,
    evaluate_ml_warmstart_pipeline,
)

st.set_page_config(page_title="Vol 6 · Surrogates & Drift", layout="wide")
st.title("Recipes 6.7–6.9b: Active Surrogates, Warm-Start MILPs & Drift Monitoring")

t1, t2, t3, t4, t5, t6 = st.tabs([
    "6.7 GPR Surrogate",
    "6.7b Active vs. Random",
    "6.8 Cold vs. Warm",
    "6.8b ML Warm Pipeline",
    "6.9 Drift Gate",
    "6.9b 4-Regime ROC",
])

with t1:
    n_init = st.slider("Initial Samples", 4, 12, 6, 1, key="v6_7_ni")
    n_iters = st.slider("Active Iterations", 4, 16, 8, 1, key="v6_7_it")
    kappa = st.slider("LCB Exploration Weight (kappa)", 0.2, 3.0, 1.96, 0.2, key="v6_7_k")
    if st.button("Run Optimization", type="primary", key="run_v6_7"):
        res = run_active_surrogate_optimization(default_engineering_simulator, [(0.0, 1.0), (0.0, 1.0)], n_init=n_init, n_active_iters=n_iters, kappa=kappa, seed=42)
        st.session_state["res::v6_7"] = (res, json.dumps({"n_init": n_init, "n_iters": n_iters, "kappa": kappa}).encode("utf-8"))
    if "res::v6_7" in st.session_state:
        res, inp = st.session_state["res::v6_7"]
        render_solver_status_banner(res.status)
        render_scenario_comparison("v6_7", {"Best Verified Obj": res.best_true_objective, "True Evaluations": float(res.total_true_evaluations), "Final Abs Error": res.final_abs_error})
        log_df = pd.DataFrame([i.model_dump() for i in res.iteration_logs])
        st.plotly_chart(px.line(log_df, x="iteration", y=["predicted_mean", "true_value"], title="GPR Surrogate vs. True Simulator Convergence"), use_container_width=True)
        render_export_bar("6.7", "Volume 6", inp, "sklearn-GPR", res.status, True, {"best_true_objective": res.best_true_objective}, log_df)

with t2:
    if st.button("Run Optimization", type="primary", key="run_v6_7b"):
        rep = benchmark_surrogate_vs_random_and_kappa(n_init=6, n_active_iters=10, kappas=(0.5, 1.0, 1.96, 3.0))
        st.session_state["res::v6_7b"] = (rep, b"vol06_6_7b_benchmark")
    if "res::v6_7b" in st.session_state:
        rep, inp = st.session_state["res::v6_7b"]
        render_solver_status_banner("ok")
        conv_df = pd.DataFrame({"eval": list(range(1, len(rep.active_best_by_eval) + 1)), "Active GPR": rep.active_best_by_eval, "Random Search": rep.random_best_by_eval})
        k_df = pd.DataFrame([k.model_dump() for k in rep.kappa_sweep])
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(px.line(conv_df, x="eval", y=["Active GPR", "Random Search"], markers=True, title="Best Verified Objective vs. Evaluations"), use_container_width=True)
        with c2:
            st.plotly_chart(px.bar(k_df, x="kappa", y="best_true_objective", title="LCB Exploration Weight (kappa) Sensitivity"), use_container_width=True)
        render_export_bar("6.7b", "Volume 6", inp, "sklearn-GPR", "ok", True, {"random_final_best": rep.random_final_best, "active_final_best": rep.active_result.best_true_objective}, k_df)

with t3:
    if st.button("Run Optimization", type="primary", key="run_v6_8"):
        costs = np.array([4.0, 5.0, 7.0, 3.0, 6.0, 8.0, 5.0, 9.0, 4.0, 6.0])
        vals = np.array([10.0, 12.0, 16.0, 7.0, 13.0, 19.0, 11.0, 21.0, 9.0, 14.0])
        hint = np.array([1, 1, 0, 1, 0, 1, 0, 0, 1, 0])
        res = benchmark_cold_vs_warm_knapsack(costs, vals, budget=24.0, predicted_hint=hint)
        st.session_state["res::v6_8"] = (res, json.dumps({"costs": costs.tolist(), "vals": vals.tolist()}).encode("utf-8"))
    if "res::v6_8" in st.session_state:
        res, inp = st.session_state["res::v6_8"]
        render_solver_status_banner(res.warm_status)
        render_scenario_comparison("v6_8", {"Cold Time (s)": res.cold_solve_time_s, "Warm Time (s)": res.warm_solve_time_s, "Speedup (x)": res.speedup_factor, "Hint Accuracy (%)": res.hint_match_accuracy_pct})
        detail_df = pd.DataFrame([res.model_dump()])
        st.dataframe(detail_df, use_container_width=True, hide_index=True)
        render_export_bar("6.8", "Volume 6", inp, "highs+warmstart", res.warm_status, res.cold_objective == res.warm_objective, {"speedup_factor": res.speedup_factor}, detail_df)

with t4:
    ws_df, wsb = load_or_upload_csv("v6_8b_ws", "vol06/veridia_warmstart_projects.csv", "Warm-Start Projects CSV")
    if st.button("Run Optimization", type="primary", key="run_v6_8b"):
        rep = evaluate_ml_warmstart_pipeline(ws_df["cost_k_dollar"].to_numpy(), ws_df["value_k_dollar"].to_numpy(), n_train=20, n_test=6)
        st.session_state["res::v6_8b"] = (rep, wsb)
    if "res::v6_8b" in st.session_state:
        rep, inp = st.session_state["res::v6_8b"]
        render_solver_status_banner("ok")
        render_scenario_comparison("v6_8b", {"Avg Hint Accuracy (%)": rep.avg_hint_accuracy_pct, "Raw Feasible (%)": rep.raw_feasible_rate_pct, "Optimal Match (%)": rep.optimal_match_rate_pct, "Avg Speedup (x)": rep.avg_speedup_factor})
        inst_df = pd.DataFrame([i.model_dump() for i in rep.instances])
        st.dataframe(inst_df, use_container_width=True, hide_index=True)
        render_export_bar("6.8b", "Volume 6", inp, "highs+logreg", "ok", True, {"avg_hint_accuracy_pct": rep.avg_hint_accuracy_pct}, inst_df)

with t5:
    bias = st.slider("Simulated Sensor Bias Drift", -4.0, 6.0, 2.8, 0.2, key="v6_9_bias")
    z_thr = st.slider("Z-Score Threshold", 2.0, 5.0, 3.0, 0.5, key="v6_9_z")
    ewma_thr = st.slider("EWMA Drift Threshold", 0.5, 5.0, 2.0, 0.25, key="v6_9_ew")
    pred = [10.0] * 12
    obs = [10.1, 9.9, 10.0, 10.2, 10.0, 10.1 + 0.3 * bias, 10.0 + 0.6 * bias, 10.2 + 0.8 * bias, 10.0 + bias, 10.1 + bias, 9.9 + bias, 10.0 + bias]
    if st.button("Run Optimization", type="primary", key="run_v6_9"):
        res = monitor_digital_twin_drift(obs, pred, baseline_mean_err=0.0, baseline_std_err=0.5, z_threshold=z_thr, ewma_drift_threshold=ewma_thr)
        st.session_state["res::v6_9"] = (res, json.dumps({"obs": obs, "pred": pred}).encode("utf-8"))
    if "res::v6_9" in st.session_state:
        res, inp = st.session_state["res::v6_9"]
        render_solver_status_banner(res.status, label="Drift Gate Status")
        render_scenario_comparison("v6_9", {"Latest Residual": res.latest_residual, "Max |Z-Score|": res.max_abs_zscore, "Latest EWMA Err": res.latest_ewma_err})
        fig = go.Figure()
        fig.add_trace(go.Scatter(name="Observed", y=obs))
        fig.add_trace(go.Scatter(name="Predicted", y=pred, line=dict(dash="dash")))
        fig.update_layout(title="Observed Telemetry vs. Digital-Twin Prediction")
        st.plotly_chart(fig, use_container_width=True)
        detail_df = pd.DataFrame({"step": list(range(len(obs))), "observed": obs, "predicted": pred, "residual": [round(o - p, 3) for o, p in zip(obs, pred, strict=True)]})
        render_export_bar("6.9", "Volume 6", inp, "numpy-SPC-EWMA", res.status, True, {"safe_fallback_active": res.safe_fallback_active}, detail_df, drift_fallback_active=res.safe_fallback_active)

with t6:
    tel_df, tb = load_or_upload_csv("v6_9b_tel", "vol06/veridia_twin_telemetry.csv", "Telemetry CSV (6.9b)")
    if st.button("Run Optimization", type="primary", key="run_v6_9b"):
        rep = simulate_digital_twin_regimes_and_roc(tel_df)
        st.session_state["res::v6_9b"] = (rep, tb)
    if "res::v6_9b" in st.session_state:
        rep, inp = st.session_state["res::v6_9b"]
        render_solver_status_banner("ok")
        sum_df = pd.DataFrame([{"regime": r.regime_name, "status": r.result.status, "max_z": r.result.max_abs_zscore, "ewma": r.result.latest_ewma_err, "stuck": r.result.stuck_sensor_detected, "fallback": r.result.safe_fallback_active} for r in rep.regimes])
        sw_df = pd.DataFrame([s.model_dump() for s in rep.threshold_sweep])
        st.dataframe(sum_df, use_container_width=True, hide_index=True)
        st.plotly_chart(px.line(sw_df, x="ewma_threshold", y="detection_lag_steps", markers=True, title="EWMA Threshold vs. Drift Detection Lag (Steps)"), use_container_width=True)
        render_export_bar("6.9b", "Volume 6", inp, "numpy-SPC-EWMA", "ok", True, {"regimes_tested": len(rep.regimes)}, sw_df)
