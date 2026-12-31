"""Tests for Recipe 1.1: Multi-period capital rationing MILP."""

import pytest
from pydantic import ValidationError

from infraopt.recipes.capital_rationing import solve_capital_rationing
from infraopt.schemas.portfolio import CandidateItem, PeriodBudget, PortfolioProblem


def test_missing_budget_period_raises_validation_error():
    with pytest.raises(ValidationError, match="Missing budget rows"):
        PortfolioProblem(
            candidates=[CandidateItem(asset_id="RD-1", period=2, cost=100.0, value=50.0)],
            budgets=[PeriodBudget(period=1, budget=500.0)],
        )


def test_capital_rationing_hand_verified_optimum():
    problem = PortfolioProblem(
        candidates=[
            CandidateItem(asset_id="A", period=1, cost=400.0, value=80.0),
            CandidateItem(asset_id="B", period=1, cost=600.0, value=95.0),
            CandidateItem(asset_id="C", period=1, cost=300.0, value=55.0),
        ],
        budgets=[PeriodBudget(period=1, budget=750.0)],
    )
    result = solve_capital_rationing(problem)

    assert result.status.lower() == "optimal"
    assert result.objective_value == pytest.approx(135.0, rel=1e-4)
    assert result.total_cost <= 750.0
    assert set(result.selected_ids) == {"A@T1", "C@T1"}


def test_mandatory_asset_is_always_selected():
    problem = PortfolioProblem(
        candidates=[
            CandidateItem(asset_id="CRIT", period=1, cost=500.0, value=10.0, mandatory=True),
            CandidateItem(asset_id="OPT", period=1, cost=400.0, value=90.0, mandatory=False),
        ],
        budgets=[PeriodBudget(period=1, budget=600.0)],
    )
    result = solve_capital_rationing(problem)

    assert result.status.lower() == "optimal"
    assert "CRIT@T1" in result.selected_ids
    assert "OPT@T1" not in result.selected_ids


def test_at_most_one_period_per_asset():
    problem = PortfolioProblem(
        candidates=[
            CandidateItem(asset_id="RD-1", period=1, cost=100.0, value=50.0),
            CandidateItem(asset_id="RD-1", period=2, cost=100.0, value=70.0),
            CandidateItem(asset_id="RD-2", period=1, cost=100.0, value=40.0),
        ],
        budgets=[
            PeriodBudget(period=1, budget=200.0),
            PeriodBudget(period=2, budget=200.0),
        ],
    )
    result = solve_capital_rationing(problem)
    assert result.status == "optimal"
    assert "RD-1@T2" in result.selected_ids
    assert "RD-1@T1" not in result.selected_ids
    assert result.objective_value == pytest.approx(110.0, rel=1e-4)
