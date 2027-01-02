"""Recipe 2.4: Two-way arterial green-wave coordination using MAXBAND MILP + cycle/speed sweep."""

import pandas as pd
import pyomo.environ as pyo
from pydantic import BaseModel

from infraopt.solvers.router import SolverConfig, is_optimal_or_feasible, solve_pyomo_model


class MaxbandResult(BaseModel):
    status: str
    cycle_length_s: float
    outbound_band_s: float
    inbound_band_s: float
    bandwidth_efficiency_pct: float
    offsets_s: dict[str, float]


class MaxbandSweepPoint(BaseModel):
    cycle_length_s: float
    design_speed_kmh: float
    outbound_band_s: float
    inbound_band_s: float
    total_band_s: float
    efficiency_pct: float


def solve_maxband_corridor(
    intersections_df: pd.DataFrame,
    cycle_length_s: float = 90.0,
    design_speed_kmh: float = 50.0,
    outbound_weight: float = 0.5,
    symmetric_bands: bool = True,
    solver_cfg: SolverConfig | None = None,
) -> MaxbandResult:
    """Maximize two-way arterial green-wave bandwidth using MAXBAND MILP."""
    cfg = solver_cfg or SolverConfig(backend="highs", time_limit_s=15.0)
    df = intersections_df.sort_values("distance_m").reset_index(drop=True)
    n = len(df)
    if n < 2:
        raise ValueError("MAXBAND requires at least 2 signalized intersections.")

    ids = df["signal_id"].astype(str).tolist()
    dist_m = df["distance_m"].astype(float).tolist()
    red_frac = df["red_fraction"].astype(float).tolist()
    speed_ms = design_speed_kmh / 3.6
    t_norm = [(dist_m[i + 1] - dist_m[i]) / (speed_ms * cycle_length_s) for i in range(n - 1)]

    model = pyo.ConcreteModel()
    model.I = pyo.RangeSet(0, n - 1)
    model.Seg = pyo.RangeSet(0, n - 2)

    model.b_out = pyo.Var(bounds=(0.0, 1.0))
    model.b_in = pyo.Var(bounds=(0.0, 1.0))
    model.w_out = pyo.Var(model.I, bounds=(0.0, 1.0))
    model.w_in = pyo.Var(model.I, bounds=(0.0, 1.0))
    max_wrap = max(4, int(max(t_norm, default=1.0) * 2.5) + 2)
    model.m = pyo.Var(model.Seg, domain=pyo.Integers, bounds=(-max_wrap, max_wrap))

    model.obj = pyo.Objective(
        expr=outbound_weight * model.b_out + (1.0 - outbound_weight) * model.b_in,
        sense=pyo.maximize,
    )
    model.fit_out = pyo.Constraint(
        model.I, rule=lambda m, i: m.w_out[i] + m.b_out <= 1.0 - red_frac[i]
    )
    model.fit_in = pyo.Constraint(
        model.I, rule=lambda m, i: m.w_in[i] + m.b_in <= 1.0 - red_frac[i]
    )
    if symmetric_bands:
        model.sym = pyo.Constraint(expr=model.b_out == model.b_in)

    model.loop = pyo.Constraint(
        model.Seg,
        rule=lambda m, i: (m.w_out[i] + m.w_in[i])
        - (m.w_out[i + 1] + m.w_in[i + 1])
        + 2.0 * t_norm[i]
        == m.m[i] + (red_frac[i + 1] - red_frac[i]),
    )

    meta = solve_pyomo_model(model, cfg)
    if not is_optimal_or_feasible(meta.termination):
        return MaxbandResult(
            status=meta.termination,
            cycle_length_s=cycle_length_s,
            outbound_band_s=0.0,
            inbound_band_s=0.0,
            bandwidth_efficiency_pct=0.0,
            offsets_s={},
        )

    b_out = float(pyo.value(model.b_out))
    b_in = float(pyo.value(model.b_in))

    offsets: dict[str, float] = {ids[0]: 0.0}
    cum_offset = 0.0
    for i in range(n - 1):
        delta = t_norm[i] + float(pyo.value(model.w_out[i])) - float(pyo.value(model.w_out[i + 1]))
        cum_offset = (cum_offset + delta) % 1.0
        offsets[ids[i + 1]] = round(cum_offset * cycle_length_s, 1)

    max_possible = min(1.0 - r for r in red_frac)
    eff_pct = ((b_out + b_in) / (2.0 * max_possible)) * 100.0 if max_possible > 0 else 0.0

    return MaxbandResult(
        status=meta.termination,
        cycle_length_s=cycle_length_s,
        outbound_band_s=round(b_out * cycle_length_s, 1),
        inbound_band_s=round(b_in * cycle_length_s, 1),
        bandwidth_efficiency_pct=round(eff_pct, 1),
        offsets_s=offsets,
    )


def sweep_maxband_cycle_speed(
    intersections_df: pd.DataFrame,
    cycles_s: tuple[float, ...] = (70.0, 80.0, 90.0, 100.0, 110.0),
    speeds_kmh: tuple[float, ...] = (40.0, 45.0, 50.0, 55.0, 60.0),
    outbound_weight: float = 0.5,
    symmetric_bands: bool = True,
    solver_cfg: SolverConfig | None = None,
) -> list[MaxbandSweepPoint]:
    """Sweep cycle length and progression speed to map MAXBAND bandwidth efficiency."""
    grid: list[MaxbandSweepPoint] = []
    for cyc in cycles_s:
        for spd in speeds_kmh:
            res = solve_maxband_corridor(
                intersections_df,
                cycle_length_s=float(cyc),
                design_speed_kmh=float(spd),
                outbound_weight=outbound_weight,
                symmetric_bands=symmetric_bands,
                solver_cfg=solver_cfg,
            )
            grid.append(
                MaxbandSweepPoint(
                    cycle_length_s=float(cyc),
                    design_speed_kmh=float(spd),
                    outbound_band_s=res.outbound_band_s,
                    inbound_band_s=res.inbound_band_s,
                    total_band_s=round(res.outbound_band_s + res.inbound_band_s, 1),
                    efficiency_pct=res.bandwidth_efficiency_pct,
                )
            )
    return grid
