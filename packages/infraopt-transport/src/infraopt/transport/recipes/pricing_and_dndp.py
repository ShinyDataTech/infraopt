"""Recipe 2.3: Marginal-cost tolling, second-best cordon pricing, and budgeted DNDP."""

from itertools import combinations

import pandas as pd
from pydantic import BaseModel

from infraopt.transport.recipes.traffic_assignment import solve_traffic_assignment


class TollResult(BaseModel):
    ue_vht: float
    so_vht: float
    price_of_anarchy: float
    time_saved_vht: float
    annual_benefit_dollar: float
    link_tolls_dollar: dict[str, float]


class UpgradeCandidateResult(BaseModel):
    link_id: str
    capex_dollar: float
    vht_saved_per_hour: float
    bcr_proxy: float


class CordonTollPoint(BaseModel):
    toll_dollar: float
    total_vht: float
    vht_saved_vs_ue: float
    cordon_flow_vph: float
    hourly_revenue_dollar: float
    annual_welfare_gain_dollar: float
    pct_of_first_best: float


class CordonTollResult(BaseModel):
    cordon_links: list[str]
    first_best_annual_benefit_dollar: float
    optimal_cordon_toll_dollar: float
    optimal_annual_welfare_dollar: float
    pct_first_best_captured: float
    curve: list[CordonTollPoint]


class DNDPPortfolioResult(BaseModel):
    budget_dollar: float
    base_ue_vht: float
    optimal_links: list[str]
    optimal_capex_dollar: float
    optimal_ue_vht: float
    optimal_vht_saved: float
    optimal_annual_benefit_dollar: float
    greedy_links: list[str]
    greedy_capex_dollar: float
    greedy_vht_saved: float
    interaction_gap_vht: float


def compute_first_best_tolls(
    links_df: pd.DataFrame,
    od_df: pd.DataFrame,
    vot_dollar_per_h: float = 28.0,
    peak_hours_per_year: float = 750.0,
    alpha: float = 0.15,
    beta: float = 4.0,
) -> TollResult:
    """Compute first-best marginal-cost tolls ($) that turn UE into SO."""
    ue = solve_traffic_assignment(links_df, od_df, mode="UE", alpha=alpha, beta=beta)
    so = solve_traffic_assignment(links_df, od_df, mode="SO", alpha=alpha, beta=beta)

    tolls: dict[str, float] = {}
    for row in links_df.itertuples(index=False):
        lid = str(row.link_id)
        t0_min = (float(row.length_km) / float(row.free_speed_kmh)) * 60.0
        vc_so = so.link_vc_ratios.get(lid, 0.0)
        ext_min = t0_min * alpha * beta * (vc_so**beta)
        tolls[lid] = round(vot_dollar_per_h * (ext_min / 60.0), 2)

    time_saved = max(0.0, ue.total_vht - so.total_vht)
    poa = ue.total_vht / so.total_vht if so.total_vht > 0 else 1.0
    annual_benefit = time_saved * vot_dollar_per_h * peak_hours_per_year

    return TollResult(
        ue_vht=ue.total_vht,
        so_vht=so.total_vht,
        price_of_anarchy=round(poa, 4),
        time_saved_vht=round(time_saved, 2),
        annual_benefit_dollar=round(annual_benefit, 2),
        link_tolls_dollar=tolls,
    )


def screen_capacity_upgrades(
    links_df: pd.DataFrame,
    od_df: pd.DataFrame,
    candidates_df: pd.DataFrame,
    vot_dollar_per_h: float = 28.0,
    peak_hours_per_year: float = 750.0,
) -> list[UpgradeCandidateResult]:
    """Rank candidate lane/capacity upgrades by VHT delay saved per dollar of CapEx."""
    base_ue = solve_traffic_assignment(links_df, od_df, mode="UE")
    results: list[UpgradeCandidateResult] = []

    for cand in candidates_df.itertuples(index=False):
        lid = str(cand.link_id)
        added_cap = float(cand.added_capacity_vph)
        capex = float(cand.capex_dollar)

        mod_links = links_df.copy()
        mod_links.loc[mod_links["link_id"].astype(str) == lid, "capacity_vph"] += added_cap
        new_ue = solve_traffic_assignment(mod_links, od_df, mode="UE")

        vht_saved = max(0.0, base_ue.total_vht - new_ue.total_vht)
        annual_val = vht_saved * vot_dollar_per_h * peak_hours_per_year
        bcr_proxy = annual_val / capex if capex > 0 else 0.0

        results.append(
            UpgradeCandidateResult(
                link_id=lid,
                capex_dollar=round(capex, 2),
                vht_saved_per_hour=round(vht_saved, 3),
                bcr_proxy=round(bcr_proxy, 4),
            )
        )

    return sorted(results, key=lambda r: r.bcr_proxy, reverse=True)


def evaluate_cordon_toll(
    links_df: pd.DataFrame,
    od_df: pd.DataFrame,
    cordon_link_ids: list[str],
    toll_levels_dollar: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0),
    vot_dollar_per_h: float = 28.0,
    peak_hours_per_year: float = 750.0,
    alpha: float = 0.15,
    beta: float = 4.0,
) -> CordonTollResult:
    """Evaluate second-best uniform cordon tolls via generalized-cost offset on cordon links."""
    fb = compute_first_best_tolls(
        links_df, od_df, vot_dollar_per_h=vot_dollar_per_h,
        peak_hours_per_year=peak_hours_per_year, alpha=alpha, beta=beta,
    )
    base_ue = solve_traffic_assignment(links_df, od_df, mode="UE", alpha=alpha, beta=beta)
    cordon_set = {str(x) for x in cordon_link_ids}

    curve: list[CordonTollPoint] = []
    for toll in toll_levels_dollar:
        # Express toll in equivalent free-flow time added by inflating link length proportionally
        mod_links = links_df.copy()
        extra_min = (float(toll) / vot_dollar_per_h) * 60.0
        for idx, row in mod_links.iterrows():
            if str(row["link_id"]) in cordon_set:
                base_t0 = (float(row["length_km"]) / float(row["free_speed_kmh"])) * 60.0
                if base_t0 > 0:
                    mod_links.at[idx, "length_km"] = float(row["length_km"]) * (
                        (base_t0 + extra_min) / base_t0
                    )
        # Solve UE on generalized-cost graph, then evaluate true travel time on physical links
        gen_ue = solve_traffic_assignment(mod_links, od_df, mode="UE", alpha=alpha, beta=beta)
        true_vht = 0.0
        cordon_flow = 0.0
        for row in links_df.itertuples(index=False):
            lid = str(row.link_id)
            f = gen_ue.link_flows_vph.get(lid, 0.0)
            t0_min = (float(row.length_km) / float(row.free_speed_kmh)) * 60.0
            cap = float(row.capacity_vph)
            t_min = t0_min * (1.0 + alpha * ((max(f, 0.0) / cap) ** beta))
            true_vht += f * (t_min / 60.0)
            if lid in cordon_set:
                cordon_flow += f
        saved_vht = base_ue.total_vht - true_vht
        annual_gain = saved_vht * vot_dollar_per_h * peak_hours_per_year
        pct_fb = (
            (annual_gain / fb.annual_benefit_dollar) * 100.0
            if fb.annual_benefit_dollar > 0
            else 0.0
        )
        curve.append(
            CordonTollPoint(
                toll_dollar=round(float(toll), 2),
                total_vht=round(true_vht, 2),
                vht_saved_vs_ue=round(saved_vht, 2),
                cordon_flow_vph=round(cordon_flow, 1),
                hourly_revenue_dollar=round(cordon_flow * float(toll), 2),
                annual_welfare_gain_dollar=round(annual_gain, 2),
                pct_of_first_best=round(pct_fb, 1),
            )
        )

    best_pt = max(curve, key=lambda p: p.annual_welfare_gain_dollar)
    return CordonTollResult(
        cordon_links=sorted(cordon_set),
        first_best_annual_benefit_dollar=fb.annual_benefit_dollar,
        optimal_cordon_toll_dollar=best_pt.toll_dollar,
        optimal_annual_welfare_dollar=best_pt.annual_welfare_gain_dollar,
        pct_first_best_captured=best_pt.pct_of_first_best,
        curve=curve,
    )


def solve_budgeted_dndp_portfolio(
    links_df: pd.DataFrame,
    od_df: pd.DataFrame,
    candidates_df: pd.DataFrame,
    budget_dollar: float,
    vot_dollar_per_h: float = 28.0,
    peak_hours_per_year: float = 750.0,
) -> DNDPPortfolioResult:
    """Solve exact budgeted discrete network design (DNDP) vs. greedy BCR selection."""
    base_ue = solve_traffic_assignment(links_df, od_df, mode="UE")
    ranked = screen_capacity_upgrades(
        links_df, od_df, candidates_df, vot_dollar_per_h, peak_hours_per_year
    )
    cand_rows = [
        (str(r.link_id), float(r.added_capacity_vph), float(r.capex_dollar))
        for r in candidates_df.itertuples(index=False)
    ]
    cand_map = {lid: (cap, cost) for lid, cap, cost in cand_rows}

    # Greedy selection by single-link BCR proxy
    greedy_links: list[str] = []
    greedy_spend = 0.0
    for item in ranked:
        if greedy_spend + item.capex_dollar <= budget_dollar:
            greedy_links.append(item.link_id)
            greedy_spend += item.capex_dollar

    def eval_bundle(selected: list[str]) -> tuple[float, float]:
        mod = links_df.copy()
        for lid in selected:
            add_cap, _ = cand_map[lid]
            mod.loc[mod["link_id"].astype(str) == lid, "capacity_vph"] += add_cap
        ue = solve_traffic_assignment(mod, od_df, mode="UE")
        return ue.total_vht, max(0.0, base_ue.total_vht - ue.total_vht)

    _, greedy_saved = eval_bundle(greedy_links)

    # Exact combinatorial search over feasible subsets (handles network interaction)
    best_links: list[str] = []
    best_vht = base_ue.total_vht
    best_spend = 0.0
    n = len(cand_rows)
    for r in range(1, n + 1):
        for combo in combinations(cand_rows, r):
            total_cost = sum(item[2] for item in combo)
            if total_cost > budget_dollar:
                continue
            sel = [item[0] for item in combo]
            vht, _ = eval_bundle(sel)
            if vht < best_vht - 1e-6:
                best_vht = vht
                best_links = sel
                best_spend = total_cost

    best_saved = max(0.0, base_ue.total_vht - best_vht)
    return DNDPPortfolioResult(
        budget_dollar=round(budget_dollar, 2),
        base_ue_vht=base_ue.total_vht,
        optimal_links=best_links,
        optimal_capex_dollar=round(best_spend, 2),
        optimal_ue_vht=round(best_vht, 2),
        optimal_vht_saved=round(best_saved, 3),
        optimal_annual_benefit_dollar=round(best_saved * vot_dollar_per_h * peak_hours_per_year, 2),
        greedy_links=greedy_links,
        greedy_capex_dollar=round(greedy_spend, 2),
        greedy_vht_saved=round(greedy_saved, 3),
        interaction_gap_vht=round(max(0.0, best_saved - greedy_saved), 3),
    )
