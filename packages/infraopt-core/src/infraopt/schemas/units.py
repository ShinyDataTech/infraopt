"""SI unit normalization helpers and matrix conditioning audits for infraopt models."""

import pandas as pd
from pydantic import BaseModel

GRAVITY_M_S2 = 9.80665
WATER_DENSITY_KG_M3 = 1000.0


def mm_to_m(value_mm: float) -> float:
    """Convert millimeters to meters."""
    return float(value_mm) / 1000.0


def m_to_mm(value_m: float) -> float:
    """Convert meters to millimeters."""
    return float(value_m) * 1000.0


def in_to_m(value_in: float) -> float:
    """Convert inches to meters."""
    return float(value_in) * 0.0254


def ft_to_m(value_ft: float) -> float:
    """Convert feet to meters."""
    return float(value_ft) * 0.3048


def km_to_m(value_km: float) -> float:
    """Convert kilometers to meters."""
    return float(value_km) * 1000.0


def kw_to_mw(value_kw: float) -> float:
    """Convert kilowatts to megawatts."""
    return float(value_kw) / 1000.0


def mw_to_kw(value_mw: float) -> float:
    """Convert megawatts to kilowatts."""
    return float(value_mw) * 1000.0


def lps_to_m3s(value_lps: float) -> float:
    """Convert liters per second to cubic meters per second."""
    return float(value_lps) / 1000.0


def m3h_to_m3s(value_m3h: float) -> float:
    """Convert cubic meters per hour to cubic meters per second."""
    return float(value_m3h) / 3600.0


def m3s_to_lps(value_m3s: float) -> float:
    """Convert cubic meters per second to liters per second."""
    return float(value_m3s) * 1000.0


def bar_to_kpa(value_bar: float) -> float:
    """Convert bar to kilopascals."""
    return float(value_bar) * 100.0


def psi_to_kpa(value_psi: float) -> float:
    """Convert pounds per square inch to kilopascals."""
    return float(value_psi) * 6.894757


def m_head_to_kpa(head_m: float, density_kg_m3: float = WATER_DENSITY_KG_M3) -> float:
    """Convert static water head (m) to gauge pressure (kPa)."""
    return float(head_m) * density_kg_m3 * GRAVITY_M_S2 / 1000.0


def kpa_to_m_head(pressure_kpa: float, density_kg_m3: float = WATER_DENSITY_KG_M3) -> float:
    """Convert gauge pressure (kPa) to static water head (m)."""
    return float(pressure_kpa) * 1000.0 / (density_kg_m3 * GRAVITY_M_S2)


_TO_SI_CONVERTERS = {
    ("mm", "m"): mm_to_m,
    ("m", "m"): float,
    ("in", "m"): in_to_m,
    ("ft", "m"): ft_to_m,
    ("km", "m"): km_to_m,
    ("L/s", "m3/s"): lps_to_m3s,
    ("m3/h", "m3/s"): m3h_to_m3s,
    ("m3/s", "m3/s"): float,
    ("bar", "kPa"): bar_to_kpa,
    ("psi", "kPa"): psi_to_kpa,
    ("m_head", "kPa"): m_head_to_kpa,
    ("kPa", "kPa"): float,
    ("kW", "MW"): kw_to_mw,
    ("MW", "MW"): float,
}


class UnitNormalizationResult(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    normalized_records: list[dict[str, float | str]]
    conversions_applied: list[str]
    target_units: dict[str, str]


class ConditioningReport(BaseModel):
    min_nonzero_magnitude: float
    max_magnitude: float
    dynamic_range_ratio: float
    status: str
    group_ranges: dict[str, dict[str, float]]
    recommended_scales: dict[str, float]


def normalize_engineering_table(
    df: pd.DataFrame,
    unit_map: dict[str, tuple[str, str]],
) -> UnitNormalizationResult:
    """Normalize mixed-unit engineering columns to canonical SI units.

    unit_map maps canonical output prefix (e.g. 'diameter') to (value_col, unit_col)
    where target SI unit is inferred automatically from the source unit family.
    """
    target_family = {
        "mm": "m",
        "m": "m",
        "in": "m",
        "ft": "m",
        "km": "m",
        "L/s": "m3/s",
        "m3/h": "m3/s",
        "m3/s": "m3/s",
        "bar": "kPa",
        "psi": "kPa",
        "m_head": "kPa",
        "kPa": "kPa",
        "kW": "MW",
        "MW": "MW",
    }
    out = df.copy()
    audit_msgs: list[str] = []
    target_units: dict[str, str] = {}

    for prefix, (val_col, unit_col) in unit_map.items():
        if val_col not in out.columns or unit_col not in out.columns:
            raise ValueError(f"Missing columns ({val_col}, {unit_col}) for '{prefix}'.")
        si_vals: list[float] = []
        chosen_target: str | None = None
        for idx, row in out.iterrows():
            src_unit = str(row[unit_col]).strip()
            raw_val = float(row[val_col])
            if src_unit not in target_family:
                raise ValueError(f"Unsupported unit '{src_unit}' at row {idx} for '{prefix}'.")
            tgt_unit = target_family[src_unit]
            if chosen_target is None:
                chosen_target = tgt_unit
            elif chosen_target != tgt_unit:
                raise ValueError(
                    f"Incompatible unit family for '{prefix}': '{src_unit}' -> '{tgt_unit}' vs '{chosen_target}'."
                )
            fn = _TO_SI_CONVERTERS[(src_unit, tgt_unit)]
            conv = float(fn(raw_val))
            si_vals.append(round(conv, 6))
            if src_unit != tgt_unit:
                asset_lbl = str(row["asset_id"]) if "asset_id" in out.columns else f"row {idx}"
                audit_msgs.append(
                    f"{asset_lbl}: {prefix} {raw_val:g} {src_unit} -> {conv:.6g} {tgt_unit}"
                )
        tgt_label = chosen_target or "unit"
        target_units[prefix] = tgt_label
        out[f"{prefix}_{tgt_label.replace('/', '_')}"] = si_vals

    return UnitNormalizationResult(
        normalized_records=out.to_dict(orient="records"),
        conversions_applied=audit_msgs,
        target_units=target_units,
    )


def audit_matrix_conditioning(
    values_by_group: dict[str, list[float]],
    warn_ratio: float = 1e6,
    crit_ratio: float = 1e9,
) -> ConditioningReport:
    """Measure coefficient dynamic range ratio and recommend powers-of-10 scaling factors."""
    group_ranges: dict[str, dict[str, float]] = {}
    recommended: dict[str, float] = {}
    global_min = float("inf")
    global_max = 0.0

    for name, vals in values_by_group.items():
        mags = [abs(float(v)) for v in vals if abs(float(v)) > 0.0]
        if not mags:
            group_ranges[name] = {"min": 0.0, "max": 0.0, "median": 0.0}
            recommended[name] = 1.0
            continue
        gmin = min(mags)
        gmax = max(mags)
        sorted_m = sorted(mags)
        med = sorted_m[len(sorted_m) // 2]
        group_ranges[name] = {
            "min": round(gmin, 8),
            "max": round(gmax, 6),
            "median": round(med, 6),
        }
        global_min = min(global_min, gmin)
        global_max = max(global_max, gmax)

        # Recommend power-of-10 divisor bringing median near O(10)
        import math

        exp = round(math.log10(med)) - 1
        recommended[name] = float(10.0 ** (-exp)) if exp != 0 else 1.0

    if global_min == float("inf") or global_max == 0.0:
        ratio = 1.0
        gmin_out = 0.0
    else:
        ratio = global_max / global_min
        gmin_out = global_min

    if ratio >= crit_ratio:
        status = "critical"
    elif ratio >= warn_ratio:
        status = "warning"
    else:
        status = "good"

    return ConditioningReport(
        min_nonzero_magnitude=gmin_out,
        max_magnitude=global_max,
        dynamic_range_ratio=ratio,
        status=status,
        group_ranges=group_ranges,
        recommended_scales=recommended,
    )
