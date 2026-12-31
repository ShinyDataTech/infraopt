"""Baseline vs. scenario metric comparison helper."""

import streamlit as st


def render_scenario_comparison(
    page_key: str,
    current_kpis: dict[str, float],
) -> None:
    """Display KPI cards with automatic Baseline vs. Scenario deltas."""
    store_key = f"baseline_kpis::{page_key}"
    c_save, c_clear, c_note = st.columns([1.2, 1.2, 4.6])
    with c_save:
        if st.button("Save as Baseline", key=f"save_base_{page_key}", use_container_width=True):
            st.session_state[store_key] = dict(current_kpis)
    with c_clear:
        if st.button("Clear Baseline", key=f"clear_base_{page_key}", use_container_width=True):
            st.session_state.pop(store_key, None)

    baseline: dict[str, float] | None = st.session_state.get(store_key)
    with c_note:
        if baseline:
            st.caption("Showing deltas versus saved baseline scenario.")
        else:
            st.caption("Save the current run as a baseline to compare scenario deltas side by side.")

    if not current_kpis:
        return

    cols = st.columns(min(4, len(current_kpis)))
    for idx, (label, val) in enumerate(current_kpis.items()):
        col = cols[idx % len(cols)]
        if baseline and label in baseline:
            delta = float(val) - float(baseline[label])
            col.metric(label=label, value=f"{val:,.2f}", delta=f"{delta:+,.2f} vs. Baseline")
        else:
            col.metric(label=label, value=f"{val:,.2f}")
