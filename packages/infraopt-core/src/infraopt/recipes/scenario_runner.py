"""Recipe 13.2: Deterministic scenario runner & tornado sensitivity engine (UI-free)."""

import pandas as pd
from pydantic import BaseModel

from infraopt.recipes.blending import solve_mix_blending
from infraopt.solvers.router import SolverConfig


class ScenarioDeltaRow(BaseModel):
    parameter: str
    low_cost_dollar_m3: float
    high_cost_dollar_m3: float
    low_delta_dollar_m3: float
    high_delta_dollar_m3: float
    swing_dollar_m3: float


class TornadoSensitivityResult(BaseModel):
    base_cost_dollar_m3: float
    base_carbon_kg_m3: float
    perturbation_pct: float
    rows: list[ScenarioDeltaRow]


def run_mix_blending_tornado(
    materials_df: pd.DataFrame,
    specs_df: pd.DataFrame,
    base_carbon_cap: float = 220.0,
    perturbation_pct: float = 0.15,
    solver_cfg: SolverConfig | None = None,
) -> TornadoSensitivityResult:
    """Compute +/- perturbation tornado sensitivities for concrete mix blending."""
    base = solve_mix_blending(
        materials_df, specs_df, max_carbon_kg_m3=base_carbon_cap, solver_cfg=solver_cfg
    )
    b_cost = base.cost_per_m3
    p = float(perturbation_pct)
    rows: list[ScenarioDeltaRow] = []

    def _eval_case(label: str, mat_lo, spec_lo, cap_lo, mat_hi, spec_hi, cap_hi):
        r_lo = solve_mix_blending(mat_lo, spec_lo, max_carbon_kg_m3=cap_lo, solver_cfg=solver_cfg)
        r_hi = solve_mix_blending(mat_hi, spec_hi, max_carbon_kg_m3=cap_hi, solver_cfg=solver_cfg)
        lo_c = r_lo.cost_per_m3 if r_lo.status.lower() == "optimal" else b_cost
        hi_c = r_hi.cost_per_m3 if r_hi.status.lower() == "optimal" else b_cost
        rows.append(
            ScenarioDeltaRow(
                parameter=label,
                low_cost_dollar_m3=round(lo_c, 2),
                high_cost_dollar_m3=round(hi_c, 2),
                low_delta_dollar_m3=round(lo_c - b_cost, 2),
                high_delta_dollar_m3=round(hi_c - b_cost, 2),
                swing_dollar_m3=round(abs(hi_c - lo_c), 2),
            )
        )

    # 1. Cement price
    m_lo, m_hi = materials_df.copy(), materials_df.copy()
    m_lo.loc[m_lo["material_id"] == "CEM", "cost_per_kg"] *= 1.0 - p
    m_hi.loc[m_hi["material_id"] == "CEM", "cost_per_kg"] *= 1.0 + p
    _eval_case("Cement Price", m_lo, specs_df, base_carbon_cap, m_hi, specs_df, base_carbon_cap)

    # 2. Slag price
    m_lo, m_hi = materials_df.copy(), materials_df.copy()
    m_lo.loc[m_lo["material_id"] == "SLAG", "cost_per_kg"] *= 1.0 - p
    m_hi.loc[m_hi["material_id"] == "SLAG", "cost_per_kg"] *= 1.0 + p
    _eval_case("Slag Price", m_lo, specs_df, base_carbon_cap, m_hi, specs_df, base_carbon_cap)

    # 3. Carbon cap
    _eval_case(
        "Embodied Carbon Cap",
        materials_df,
        specs_df,
        base_carbon_cap * (1.0 - p),
        materials_df,
        specs_df,
        base_carbon_cap * (1.0 + p),
    )

    # 4. Aggregate price (Sand + Gravel)
    m_lo, m_hi = materials_df.copy(), materials_df.copy()
    m_lo.loc[m_lo["material_id"].isin(["SAND", "GRAV"]), "cost_per_kg"] *= 1.0 - p
    m_hi.loc[m_hi["material_id"].isin(["SAND", "GRAV"]), "cost_per_kg"] *= 1.0 + p
    _eval_case("Virgin Aggregate Price", m_lo, specs_df, base_carbon_cap, m_hi, specs_df, base_carbon_cap)

    # 5. Minimum binder spec
    s_lo, s_hi = specs_df.copy(), specs_df.copy()
    s_lo.loc[s_lo["attr"] == "binder", "min_val"] *= 1.0 - p
    s_hi.loc[s_hi["attr"] == "binder", "min_val"] *= 1.0 + p
    _eval_case("Min Binder Spec", materials_df, s_lo, base_carbon_cap, materials_df, s_hi, base_carbon_cap)

    rows.sort(key=lambda r: r.swing_dollar_m3, reverse=True)
    return TornadoSensitivityResult(
        base_cost_dollar_m3=base.cost_per_m3,
        base_carbon_kg_m3=base.carbon_per_m3,
        perturbation_pct=round(p * 100.0, 1),
        rows=rows,
    )
