"""Typed Pydantic schemas for multi-period portfolio optimization."""

from pydantic import BaseModel, Field, model_validator


class CandidateItem(BaseModel):
    asset_id: str = Field(..., min_length=1)
    period: int = Field(..., ge=1)
    cost: float = Field(..., gt=0.0)
    value: float = Field(..., ge=0.0)
    crew_days: float = Field(default=0.0, ge=0.0)
    mandatory: bool = False


class PeriodBudget(BaseModel):
    period: int = Field(..., ge=1)
    budget: float = Field(..., ge=0.0)
    crew_limit: float = Field(default=1e9, ge=0.0)


class PortfolioProblem(BaseModel):
    currency: str = "$"
    candidates: list[CandidateItem] = Field(..., min_length=1)
    budgets: list[PeriodBudget] = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_periods_match_budgets(self) -> "PortfolioProblem":
        budget_periods = {b.period for b in self.budgets}
        candidate_periods = {c.period for c in self.candidates}
        missing = sorted(candidate_periods - budget_periods)
        if missing:
            raise ValueError(f"Missing budget rows for periods: {missing}")
        if len(budget_periods) != len(self.budgets):
            raise ValueError("Duplicate period rows found in budgets.")
        return self


class SolveResult(BaseModel):
    status: str
    objective_value: float
    total_cost: float
    selected_ids: list[str]
    solver_backend: str
    solve_time_s: float
