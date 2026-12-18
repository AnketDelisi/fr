"""Phase 3 577-constituency Legislative simulator:
- Endogenous constituency turnout (closeness + national/dept shocks) driving 12.5% inscrits threshold
- Correlated national coalition-pact désistements (Front Républicain) across 577 seats
- Ecological-inference Round 2 vote transfers (duels vs triangulaires)
- Optional Dynamic MRP demographic constituency adjustments
"""

from __future__ import annotations

from typing import Any
import numpy as np

from model.bayesian.mrp import build_or_load_insee_demographics
from model.bayesian.transfers import compute_legislative_r2_votes, load_ei_transfers
from model.config import ModelConfig, load_config
from model.ingest.datagouv import load_577_constituencies


def simulate_legislative_577(
    leg_r1_draws: np.ndarray,
    config: ModelConfig | None = None,
    constituency_data: dict[str, Any] | None = None,
    mrp_alr_offsets: np.ndarray | None = None,
    random_seed: int = 202706,
) -> dict[str, Any]:
    """Simulate all 577 French legislative constituencies across posterior R1 draws."""
    cfg = config or load_config()
    blocs = cfg.bloc_ids
    n_blocs = len(blocs)
    n_draws = leg_r1_draws.shape[0]
    rng = np.random.default_rng(random_seed)

    ref = constituency_data or load_577_constituencies(fetch_online=False)
    ei_cfg = load_ei_transfers()
    circos = ref["constituencies"]
    n_circos = len(circos)

    base_mat = np.array([[c["shares_2024_r1"][b] for b in blocs] for c in circos], dtype=float)
    base_nat = np.array([ref["national_r1_shares"][b] for b in blocs], dtype=float)
    turnout_2024 = np.clip(np.array([c["turnout_2024_r1"] for c in circos], dtype=float), 0.25, 0.85)
    dept_codes = [c["dept_code"] for c in circos]
    unique_depts = sorted(set(dept_codes))
    dept_idx = np.array([unique_depts.index(dc) for dc in dept_codes], dtype=int)

    regions = [str(c.get("region", "Autre")) for c in circos]
    unique_regions = sorted(set(regions))
    reg_idx = np.array([unique_regions.index(r) for r in regions], dtype=int)

    # Load INSEE 577 demographic covariates for spatial/demographic swing covariance
    demog_payload = build_or_load_insee_demographics(constituency_data=ref)
    demog_by_id = {row["id"]: row for row in demog_payload.get("constituencies", [])}
    urban_raw = np.array([float(demog_by_id.get(c["id"], {}).get("urban_index", 0.5)) for c in circos], dtype=float)
    income_raw = np.array([float(demog_by_id.get(c["id"], {}).get("income_norm", 0.5)) for c in circos], dtype=float)
    z_urban = np.clip((urban_raw - urban_raw.mean()) / max(urban_raw.std(), 1e-4), -2.5, 2.5)
    z_income = np.clip((income_raw - income_raw.mean()) / max(income_raw.std(), 1e-4), -2.5, 2.5)

    # Sitting 2024 incumbent mask for prime au sortant bonus
    inc_mask = np.zeros((n_circos, n_blocs), dtype=float)
    for i_c, c in enumerate(circos):
        inc_b = str(c.get("incumbent_2024_bloc") or c.get("winner_2024_approx") or "").strip()
        if inc_b in blocs:
            inc_mask[i_c, blocs.index(inc_b)] = 1.0

    log_base_circ = np.log(np.clip(base_mat, 1e-4, 1.0))
    if mrp_alr_offsets is not None and mrp_alr_offsets.shape == (n_circos, n_blocs):
        log_base_circ = log_base_circ + mrp_alr_offsets

    log_base_nat = np.log(np.clip(base_nat, 1e-4, 1.0))
    delta_nat = np.log(np.clip(leg_r1_draws, 1e-4, 1.0)) - log_base_nat[None, :]

    # 4-factor correlated swing covariance:
    # national + macro-region + urban/rural + income/education + département + constituency + incumbency
    region_shock = rng.normal(0.0, 0.065, size=(n_draws, len(unique_regions), n_blocs))
    urban_swing = rng.normal(0.0, 0.055, size=(n_draws, n_blocs))
    income_swing = rng.normal(0.0, 0.055, size=(n_draws, n_blocs))
    dept_shock = rng.normal(0.0, 0.05, size=(n_draws, len(unique_depts), n_blocs))
    circ_shock = rng.normal(0.0, 0.12, size=(n_draws, n_circos, n_blocs))
    inc_alr = rng.normal(0.14, 0.05, size=(n_draws, 1, 1))

    log_s1 = (
        log_base_circ[None, :, :]
        + delta_nat[:, None, :]
        + region_shock[:, reg_idx, :]
        + urban_swing[:, None, :] * z_urban[None, :, None]
        + income_swing[:, None, :] * z_income[None, :, None]
        + dept_shock[:, dept_idx, :]
        + circ_shock
        + inc_alr * inc_mask[None, :, :]
    )
    log_s1 -= log_s1.max(axis=2, keepdims=True)
    exp_s1 = np.exp(log_s1)
    s1 = exp_s1 / exp_s1.sum(axis=2, keepdims=True)  # (D, 577, K)

    # Endogenous Turnout Model:
    # Closeness between top-2 contenders boosts local mobilization & turnout
    s1_sorted = np.sort(s1, axis=2)
    margin_1_2 = s1_sorted[:, :, -1] - s1_sorted[:, :, -2]  # (D, 577)
    logit_t_base = np.log(turnout_2024 / (1.0 - turnout_2024))
    nat_turnout_shock = rng.normal(-0.08, 0.14, size=(n_draws, 1))
    dept_turnout_shock = rng.normal(0.0, 0.09, size=(n_draws, len(unique_depts)))
    circ_turnout_noise = rng.normal(0.0, 0.08, size=(n_draws, n_circos))
    closeness_boost = 0.65 * (0.12 - np.clip(margin_1_2, 0.0, 0.30))

    logit_t = (
        logit_t_base[None, :]
        + nat_turnout_shock
        + dept_turnout_shock[:, dept_idx]
        + closeness_boost
        + circ_turnout_noise
    )
    circ_turnout = np.clip(1.0 / (1.0 + np.exp(-logit_t)), 0.25, 0.86)
    s1_inscrits = s1 * circ_turnout[:, :, None]

    rn_idx = blocs.index("RN")
    rec_idx = blocs.index("REC")
    bloc_pact_intercept = {
        "SOC_ECO": 1.55,
        "CEN": 1.25,
        "LFI": 1.05,
        "LR": 0.15,
    }

    # Shared national coalition-pact latent variable (correlates désistements across all 577 seats)
    pact_latent_draws = rng.normal(0.0, 1.15, size=n_draws)
    fr_transfer_shift_draws = rng.normal(0.0, 0.04, size=n_draws)

    seat_counts = np.zeros((n_draws, n_blocs), dtype=int)
    circo_win_counts = np.zeros((n_circos, n_blocs), dtype=int)
    desist_rates_per_draw = np.zeros(n_draws, dtype=float)
    r1_winner_total = 0
    duel_total = 0
    tri_total = 0
    quad_total = 0

    for d in range(n_draws):
        s1_d = s1[d]
        ins_d = s1_inscrits[d]
        pact_d = float(pact_latent_draws[d])
        fr_shift_d = float(fr_transfer_shift_draws[d])

        order_d = np.argsort(-s1_d, axis=1)
        top1 = order_d[:, 0]
        top2 = order_d[:, 1]
        top1_share = s1_d[np.arange(n_circos), top1]
        top1_ins = ins_d[np.arange(n_circos), top1]

        # Rule 1: Round 1 outright victory
        r1_win_mask = (top1_share > 0.50) & (top1_ins >= 0.25)
        r1_winner_total += int(r1_win_mask.sum())

        for c_idx in np.where(r1_win_mask)[0]:
            w = int(top1[c_idx])
            seat_counts[d, w] += 1
            circo_win_counts[c_idx, w] += 1

        eligible_desist = 0
        actual_desist = 0

        for c_idx in np.where(~r1_win_mask)[0]:
            qualified = np.zeros(n_blocs, dtype=bool)
            qualified[top1[c_idx]] = True
            qualified[top2[c_idx]] = True
            qualified |= (ins_d[c_idx] >= 0.125)

            n_qual_pre = int(qualified.sum())
            if n_qual_pre >= 3:
                rn_threat = (top1[c_idx] in (rn_idx, rec_idx)) or (top2[c_idx] in (rn_idx, rec_idx))
                if rn_threat:
                    rn_share = max(float(s1_d[c_idx, rn_idx]), float(s1_d[c_idx, rec_idx]))
                    for rank_pos in range(2, n_blocs):
                        cand = int(order_d[c_idx, rank_pos])
                        if not qualified[cand]:
                            continue
                        b_name = blocs[cand]
                        if b_name in bloc_pact_intercept:
                            eligible_desist += 1
                            # Correlated logistic withdrawal probability:
                            # national pact + local RN pressure (stronger when RN is ahead)
                            eta = bloc_pact_intercept[b_name] + pact_d + 2.2 * (rn_share - 0.30)
                            p_withdraw = 1.0 / (1.0 + np.exp(-np.clip(eta, -10.0, 10.0)))
                            if rng.random() < p_withdraw:
                                qualified[cand] = False
                                actual_desist += 1

            n_qual = int(qualified.sum())
            if n_qual == 2:
                duel_total += 1
            elif n_qual == 3:
                tri_total += 1
            else:
                quad_total += 1

            _, winner = compute_legislative_r2_votes(
                s1_vec=s1_d[c_idx],
                qualified_mask=qualified,
                blocs=blocs,
                config=cfg,
                ei_config=ei_cfg,
                fr_draw_shift=fr_shift_d,
            )
            seat_counts[d, winner] += 1
            circo_win_counts[c_idx, winner] += 1

        desist_rates_per_draw[d] = (actual_desist / eligible_desist) if eligible_desist > 0 else 0.0

    assert np.all(seat_counts.sum(axis=1) == n_circos)

    max_seats_per_draw = seat_counts.max(axis=1)
    seat_summary: list[dict[str, Any]] = []
    histograms: dict[str, list[dict[str, Any]]] = {}

    for k, bloc in enumerate(cfg.blocs):
        col = seat_counts[:, k]
        is_largest = (col == max_seats_per_draw) & (col > 0)
        seat_summary.append(
            {
                "bloc": bloc.id,
                "name": bloc.name,
                "short_name": bloc.short_name,
                "color": bloc.color,
                "coalition": bloc.coalition,
                "mean": round(float(np.mean(col)), 1),
                "median": int(np.round(np.median(col))),
                "q05": int(np.quantile(col, 0.05)),
                "q25": int(np.quantile(col, 0.25)),
                "q75": int(np.quantile(col, 0.75)),
                "q95": int(np.quantile(col, 0.95)),
                "prob_abs_majority": round(float(np.mean(col >= 289)), 4),
                "prob_rel_majority": round(float(np.mean(is_largest)), 4),
            }
        )
        lo, hi = int(col.min()), int(col.max())
        if hi == lo:
            histograms[bloc.id] = [{"seats": lo, "prob": 1.0}]
        else:
            step = max(1, (hi - lo) // 18)
            bins = list(range(lo, hi + step + 1, step))
            counts, edges = np.histogram(col, bins=bins)
            histograms[bloc.id] = [
                {
                    "seats": int((edges[i] + edges[i + 1]) // 2),
                    "range": f"{int(edges[i])}-{int(edges[i + 1] - 1)}",
                    "prob": round(float(counts[i] / n_draws), 4),
                }
                for i in range(len(counts))
            ]

    left_seats = seat_counts[:, blocs.index("EXG")] + seat_counts[:, blocs.index("LFI")] + seat_counts[:, blocs.index("SOC_ECO")]
    center_right_seats = seat_counts[:, blocs.index("CEN")] + seat_counts[:, blocs.index("LR")]
    far_right_seats = seat_counts[:, blocs.index("RN")] + seat_counts[:, blocs.index("REC")]
    any_single_289 = (seat_counts >= 289).any(axis=1)

    coalitions = [
        {
            "id": "left_nfp",
            "name": "Left Coalition (LFI + PS-Écolos + EXG)",
            "median_seats": int(np.round(np.median(left_seats))),
            "q05": int(np.quantile(left_seats, 0.05)),
            "q95": int(np.quantile(left_seats, 0.95)),
            "prob_289": round(float(np.mean(left_seats >= 289)), 4),
        },
        {
            "id": "center_right",
            "name": "Centre-Right Coalition (Centre + LR)",
            "median_seats": int(np.round(np.median(center_right_seats))),
            "q05": int(np.quantile(center_right_seats, 0.05)),
            "q95": int(np.quantile(center_right_seats, 0.95)),
            "prob_289": round(float(np.mean(center_right_seats >= 289)), 4),
        },
        {
            "id": "far_right",
            "name": "Nationalist Right (RN + REC)",
            "median_seats": int(np.round(np.median(far_right_seats))),
            "q05": int(np.quantile(far_right_seats, 0.05)),
            "q95": int(np.quantile(far_right_seats, 0.95)),
            "prob_289": round(float(np.mean(far_right_seats >= 289)), 4),
        },
        {
            "id": "hung_parliament",
            "name": "No Single-Bloc Absolute Majority (< 289)",
            "median_seats": int(np.round(np.median(max_seats_per_draw))),
            "q05": int(np.quantile(max_seats_per_draw, 0.05)),
            "q95": int(np.quantile(max_seats_per_draw, 0.95)),
            "prob_289": round(float(np.mean(~any_single_289)), 4),
        },
    ]

    dept_map: dict[str, dict[str, Any]] = {}
    for c_idx, c in enumerate(circos):
        dc = c["dept_code"]
        if dc not in dept_map:
            dept_map[dc] = {
                "dept_code": dc,
                "dept_name": c["dept_name"],
                "region": c["region"],
                "total_seats": 0,
                "expected_seats": {b: 0.0 for b in blocs},
            }
        dept_map[dc]["total_seats"] += 1
        probs = circo_win_counts[c_idx] / n_draws
        for k, b in enumerate(blocs):
            dept_map[dc]["expected_seats"][b] += float(probs[k])

    departements = []
    for dc in sorted(dept_map):
        item = dept_map[dc]
        exp_rounded = {b: round(v, 2) for b, v in item["expected_seats"].items()}
        top_bloc = max(exp_rounded.items(), key=lambda kv: kv[1])[0]
        departements.append(
            {
                "dept_code": item["dept_code"],
                "dept_name": item["dept_name"],
                "region": item["region"],
                "total_seats": item["total_seats"],
                "leading_bloc": top_bloc,
                "expected_seats": exp_rounded,
            }
        )

    return {
        "total_seats": n_circos,
        "majority_threshold": 289,
        "seat_summary": seat_summary,
        "coalitions": coalitions,
        "histograms": histograms,
        "round2_structure": {
            "avg_r1_outright_wins": round(r1_winner_total / n_draws, 1),
            "avg_duels": round(duel_total / n_draws, 1),
            "avg_triangulaires": round(tri_total / n_draws, 1),
            "avg_quadrangulaires": round(quad_total / n_draws, 1),
            "mean_turnout_r1": round(float(np.mean(circ_turnout)), 4),
            "mean_desistement_rate": round(float(np.mean(desist_rates_per_draw)), 4),
        },
        "departements": departements,
        "incumbents_source": ref.get("incumbents_source", "datagouv_2024_r1_approx"),
        "incumbency_bonus_alr_mean": 0.14,
        "spatial_model": "4_factor_region_urban_income_dept_incumbency",
        "seat_counts_draws": seat_counts,
        "desist_rates_draws": desist_rates_per_draw,
    }
