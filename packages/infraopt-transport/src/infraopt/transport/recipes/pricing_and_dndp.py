"""Recipe 2.3: Marginal-cost congestion tolling and discrete capacity upgrade screener."""

import pandas as pd
from pydantic import BaseModel

from infraopt.transport.recipes.traffic_assignment import solve_traffic_assignment


class TollResult(BaseModel):
    ue_vht: float
    so_vht: float
    price_of_anarchy: float
    time_saved_vht: float
    annual_benefit_nzd: float
    link_tolls_nzd: dict[str, float]


class UpgradeCandidateResult(BaseModel):
    link_id: str
    capex_nzd: float
    vht_saved_per_hour: float
    bcr_proxy: float


def compute_first_best_tolls(
    links_df: pd.DataFrame,
    od_df: pd.DataFrame,
    vot_nzd_per_h: float = 28.0,
    peak_hours_per_year: float = 750.0,
    alpha: float = 0.15,
    beta: float = 4.0,
) -> TollResult:
    """Compute first-best marginal-cost tolls (NZD) that turn UE into SO."""
    ue = solve_traffic_assignment(links_df, od_df, mode="UE", alpha=alpha, beta=beta)
    so = solve_traffic_assignment(links_df, od_df, mode="SO", alpha=alpha, beta=beta)

    tolls: dict[str, float] = {}
    for row in links_df.itertuples(index=False):
        lid = str(row.link_id)
        t0_min = (float(row.length_km) / float(row.free_speed_kmh)) * 60.0
        vc_so = so.link_vc_ratios.get(lid, 0.0)
        ext_min = t0_min * alpha * beta * (vc_so**beta)
        tolls[lid] = round(vot_nzd_per_h * (ext_min / 60.0), 2)

    time_saved = max(0.0, ue.total_vht - so.total_vht)
    poa = ue.total_vht / so.total_vht if so.total_vht > 0 else 1.0
    annual_benefit = time_saved * vot_nzd_per_h * peak_hours_per_year

    return TollResult(
        ue_vht=ue.total_vht,
        so_vht=so.total_vht,
        price_of_anarchy=round(poa, 4),
        time_saved_vht=round(time_saved, 2),
        annual_benefit_nzd=round(annual_benefit, 2),
        link_tolls_nzd=tolls,
    )


def screen_capacity_upgrades(
    links_df: pd.DataFrame,
    od_df: pd.DataFrame,
    candidates_df: pd.DataFrame,
    vot_nzd_per_h: float = 28.0,
    peak_hours_per_year: float = 750.0,
) -> list[UpgradeCandidateResult]:
    """Rank candidate lane/capacity upgrades by VHT delay saved per dollar of CapEx."""
    base_ue = solve_traffic_assignment(links_df, od_df, mode="UE")
    results: list[UpgradeCandidateResult] = []

    for cand in candidates_df.itertuples(index=False):
        lid = str(cand.link_id)
        added_cap = float(cand.added_capacity_vph)
        capex = float(cand.capex_nzd)

        mod_links = links_df.copy()
        mod_links.loc[mod_links["link_id"].astype(str) == lid, "capacity_vph"] += added_cap
        new_ue = solve_traffic_assignment(mod_links, od_df, mode="UE")

        vht_saved = max(0.0, base_ue.total_vht - new_ue.total_vht)
        annual_val = vht_saved * vot_nzd_per_h * peak_hours_per_year
        bcr_proxy = annual_val / capex if capex > 0 else 0.0

        results.append(
            UpgradeCandidateResult(
                link_id=lid,
                capex_nzd=round(capex, 2),
                vht_saved_per_hour=round(vht_saved, 3),
                bcr_proxy=round(bcr_proxy, 4),
            )
        )

    return sorted(results, key=lambda r: r.bcr_proxy, reverse=True)
