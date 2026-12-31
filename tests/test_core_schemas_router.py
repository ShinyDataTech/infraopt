"""Tests for core schemas, unit helpers, network audit, and solver router."""

import pandas as pd
import pytest

from infraopt.schemas.network_audit import audit_directed_network
from infraopt.schemas.units import (
    audit_matrix_conditioning,
    kpa_to_m_head,
    lps_to_m3s,
    m3s_to_lps,
    m_head_to_kpa,
    mm_to_m,
    normalize_engineering_table,
)
from infraopt.solvers.router import SolverConfig, check_solver_health, get_pyomo_solver


def test_unit_conversions_round_trip():
    assert mm_to_m(250.0) == pytest.approx(0.25)
    assert m3s_to_lps(lps_to_m3s(45.5)) == pytest.approx(45.5)
    assert kpa_to_m_head(m_head_to_kpa(35.0)) == pytest.approx(35.0)


def test_network_audit_passes_valid_graph():
    nodes = pd.DataFrame(
        [
            {"node_id": "N1", "demand": -100.0},
            {"node_id": "N2", "demand": 40.0},
            {"node_id": "N3", "demand": 60.0},
        ]
    )
    edges = pd.DataFrame(
        [
            {"edge_id": "E1", "from_node": "N1", "to_node": "N2", "length_m": 100.0, "capacity": 80.0, "unit_cost": 1.0},
            {"edge_id": "E2", "from_node": "N1", "to_node": "N3", "length_m": 150.0, "capacity": 80.0, "unit_cost": 2.0},
        ]
    )
    graph, report = audit_directed_network(nodes, edges)
    assert report.passed is True
    assert report.is_weakly_connected is True
    assert graph.number_of_edges() == 2


def test_network_audit_catches_bad_balance_and_missing_ref():
    nodes = pd.DataFrame([{"node_id": "N1", "demand": -50.0}, {"node_id": "N2", "demand": 20.0}])
    edges = pd.DataFrame(
        [
            {"edge_id": "E1", "from_node": "N1", "to_node": "N99", "length_m": 100.0, "capacity": 80.0, "unit_cost": 1.0},
        ]
    )
    _, report = audit_directed_network(nodes, edges)
    assert report.passed is False
    assert "N99" in report.missing_node_refs
    assert report.net_demand_balance == pytest.approx(-30.0)


def test_solver_router_highs_and_fallback():
    cfg = SolverConfig(backend="highs", time_limit_s=10.0)
    opt, used_fallback = get_pyomo_solver(cfg)
    assert opt is not None
    assert used_fallback is False

    health = check_solver_health()
    by_engine = {row["engine"]: row["available"] for row in health}
    assert by_engine["Pyomo + HiGHS (appsi_highs)"] is True
    assert by_engine["highspy"] is True


def test_unit_normalization_and_conditioning_audit():
    df = pd.DataFrame(
        [
            {"asset_id": "P1", "d_val": 300.0, "d_unit": "mm", "q_val": 100.0, "q_unit": "L/s", "p_val": 4.0, "p_unit": "bar"},
            {"asset_id": "P2", "d_val": 0.5, "d_unit": "m", "q_val": 0.2, "q_unit": "m3/s", "p_val": 350.0, "p_unit": "kPa"},
        ]
    )
    res = normalize_engineering_table(
        df,
        {"diameter": ("d_val", "d_unit"), "flow": ("q_val", "q_unit"), "pressure": ("p_val", "p_unit")},
    )
    assert res.target_units == {"diameter": "m", "flow": "m3/s", "pressure": "kPa"}
    assert res.normalized_records[0]["diameter_m"] == pytest.approx(0.3)
    assert res.normalized_records[0]["flow_m3_s"] == pytest.approx(0.1)
    assert res.normalized_records[0]["pressure_kPa"] == pytest.approx(400.0)

    cond = audit_matrix_conditioning({"budget": [4.5e7, 1.2e8], "prob": [2e-4, 5e-4]})
    assert cond.status == "critical"
    assert cond.dynamic_range_ratio > 1e10
    assert cond.recommended_scales["budget"] < 1.0
