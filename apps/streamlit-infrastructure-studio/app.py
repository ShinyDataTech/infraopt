"""Unified Streamlit Infrastructure Studio — Executive Home."""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

APP_ROOT = Path(__file__).resolve().parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from infraopt.solvers.router import check_solver_health  # noqa: E402

st.set_page_config(
    page_title="infraopt Infrastructure Studio",
    page_icon="🏗️",
    layout="wide",
)

st.title("infraopt Unified Infrastructure Optimization Studio")
st.caption(
    "Open-source 6-volume Engineering Optimization Cookbook workbench — "
    "strictly decoupled math packages, SHA-256 governance manifests, and human-in-the-loop sign-off."
)

# Executive Overview Cards
st.subheader("Series Architecture & Package Status")
volumes = [
    ("Volume 1", "infraopt-core", "Ch 1–14: Portfolios, SI units, solver benchmark, LP/duals, MCF/max-flow, MILP/UC, PWL/tiered, NLP/SOCP, MPC/DP, Pareto/TOPSIS, CVaR/EVPI, GPR+Shield, Tornado, Feasibility Audit", "01_vol01_foundations"),
    ("Volume 2", "infraopt-transport", "OD skim, UE/SO, tolls, MAXBAND, Signal MPC, CVRPTW, transit, crew, MR&R, work zones, DRT", "02_vol02_transport"),
    ("Volume 3", "infraopt-water", "Network audit, DN sizing, PRVs, ToU/VSD pumps, tank MPC, MCLP, detention, WWTP, renewal", "03_vol03_water"),
    ("Volume 4", "infraopt-power", "Grid audit, ED, DC-OPF LMPs, UC, BESS, EV depot, microgrid MPC, capacity/TEP, renewal", "04_vol04_power"),
    ("Volume 5", "infraopt-structural", "Maxwell audit, truss LP, steel MILP, RC NLP, Pareto, seismic, 1R1C, HVAC MPC, retrofit", "05_vol05_structural"),
    ("Volume 6", "infraopt-lifecycle", "ISO 55000, Weibull, Markov VoI, Dig-Once, PdM/spares, GPR, warm start, drift, 3D Pareto, manifest", "06–12_vol06_*"),
]

cols = st.columns(3)
for idx, (vol, pkg, desc, page_hint) in enumerate(volumes):
    with cols[idx % 3]:
        with st.container(border=True):
            st.markdown(f"**{vol} · `{pkg}`**")
            st.write(desc)
            st.caption(f"Studio page: `{page_hint}`")

# Live Solver Health Check
st.divider()
st.subheader("Open-Source Solver & Engine Health")
health_rows = check_solver_health()
health_df = pd.DataFrame(health_rows)
avail_count = int(health_df["available"].sum())
m1, m2, m3 = st.columns(3)
m1.metric("Available Engines", f"{avail_count} / {len(health_df)}")
m2.metric("Default LP/MILP Backend", "HiGHS (Open Source)")
audit_log = st.session_state.get("audit_log", [])
m3.metric("Session Audit Manifests", str(len(audit_log)))

st.dataframe(health_df, use_container_width=True, hide_index=True)

# Live Session SHA-256 Audit Log
st.divider()
st.subheader("Session Governance Audit Log (SHA-256)")
if audit_log:
    log_df = pd.DataFrame(
        [
            {
                "manifest_id": item.get("manifest_id"),
                "recipe_id": item.get("recipe_id"),
                "volume": item.get("volume"),
                "solver_backend": item.get("solver_backend"),
                "solver_status": item.get("solver_status"),
                "feasibility_audit_passed": item.get("feasibility_audit_passed"),
                "input_sha256": str(item.get("input_sha256", ""))[:16] + "...",
                "decision": item.get("sign_off", {}).get("decision", "pending"),
                "reviewer": item.get("sign_off", {}).get("reviewer_name", "Unassigned"),
            }
            for item in audit_log
        ]
    )
    st.dataframe(log_df, use_container_width=True, hide_index=True)
    st.download_button(
        label="Download Full Session Audit Log (JSON)",
        data=json.dumps(audit_log, indent=2),
        file_name="infraopt_session_audit_log.json",
        mime="application/json",
    )
else:
    st.info(
        "No optimization runs recorded in this session yet. "
        "Open any volume page from the sidebar and click **Run Optimization** to generate SHA-256 manifests."
    )
