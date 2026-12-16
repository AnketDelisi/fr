"""577-constituency French Legislative election simulator (exact two-round rules + désistements)."""

from __future__ import annotations

from typing import Any
import numpy as np

from model.config import ModelConfig, load_config
from model.ingest.datagouv import load_577_constituencies


def _build_transfer_tensor(
    blocs: tuple[str, ...],
    config: ModelConfig,
    fr_bonus: float = 0.10,
    temperature: float = 0.24,
) -> np.ndarray:
    """Precompute transfer matrix T[from_bloc, to_bloc] affinity score (K x K)."""
    pos = np.array([config.ideological_positions[b] for b in blocs], dtype=float)
    dist = np.abs(pos[:, None] - pos[None, :])
    affinity = np.exp(-dist / temperature)
    # Boost transfer from anti-RN blocs toward non-far-right opponents when needed
    far_right = {"RN", "REC"}
    for j, b_to in enumerate(blocs):
        if b_to not in far_right:
            for i, b_from in enumerate(blocs):
                if b_from in {"SOC_ECO", "CEN", "LR"}:
                    affinity[i, j] *= (1.0 + fr_bonus)
    return affinity


def simulate_legislative_577(
    leg_r1_draws: np.ndarray,
    config: ModelConfig | None = None,
    constituency_data: dict[str, Any] | None = None,
    random_seed: int = 202706,
) -> dict[str, Any]:
    """Simulate all 577 legislative constituencies across posterior national R1 draws.

    Implements French legislative electoral rules:
      1. Round 1 outright victory if valid share > 50% AND inscrits share >= 25%.
      2. Round 2 qualification: Top 2 always qualify + any candidate with >= 12.5% of inscrits.
      3. Tactical désistements (Front Républicain) in 3+ way races involving RN/REC.
      4. Round 2 vote transfer across remaining qualified candidates.
    """
    cfg = config or load_config()
    blocs = cfg.bloc_ids
    n_blocs = len(blocs)
    n_draws = leg_r1_draws.shape[0]
    rng = np.random.default_rng(random_seed)

    ref = constituency_data or load_577_constituencies(fetch_online=False)
    circos = ref["constituencies"]
    n_circos = len(circos)

    base_mat = np.array([[c["shares_2024_r1"][b] for b in blocs] for c in circos], dtype=float)  # (577, K)
    base_nat = np.array([ref["national_r1_shares"][b] for b in blocs], dtype=float)
    turnout_2024 = np.array([c["turnout_2024_r1"] for c in circos], dtype=float)  # (577,)
    dept_codes = [c["dept_code"] for c in circos]
    unique_depts = sorted(set(dept_codes))
    dept_idx = np.array([unique_depts.index(dc) for dc in dept_codes], dtype=int)

    # Log-odds baseline per constituency
    log_base_circ = np.log(np.clip(base_mat, 1e-4, 1.0))
    log_base_nat = np.log(np.clip(base_nat, 1e-4, 1.0))

    # Draw-level national log-odds swing: (D, K)
    delta_nat = np.log(np.clip(leg_r1_draws, 1e-4, 1.0)) - log_base_nat[None, :]

    # Correlated département swing + constituency idiosyncratic shock
    dept_shock = rng.normal(0.0, 0.08, size=(n_draws, len(unique_depts), n_blocs))
    circ_shock = rng.normal(0.0, 0.14, size=(n_draws, n_circos, n_blocs))

    log_s1 = (
        log_base_circ[None, :, :]
        + delta_nat[:, None, :]
        + dept_shock[:, dept_idx, :]
        + circ_shock
    )
    log_s1 -= log_s1.max(axis=2, keepdims=True)
    exp_s1 = np.exp(log_s1)
    s1 = exp_s1 / exp_s1.sum(axis=2, keepdims=True)  # (D, 577, K)

    # Turnout per draw & constituency (affects 12.5% & 25% of inscrits rules)
    nat_turnout_shift = rng.normal(-0.02, 0.03, size=(n_draws, 1))
    circ_turnout = np.clip(turnout_2024[None, :] + nat_turnout_shift + rng.normal(0.0, 0.02, size=(n_draws, n_circos)), 0.25, 0.85)
    s1_inscrits = s1 * circ_turnout[:, :, None]  # (D, 577, K)

    # Precompute Round 2 base transfer tensor
    transfer_base = _build_transfer_tensor(
        blocs,
        cfg,
        fr_bonus=cfg.turnout_retention_matrix.get("front_republicain_anti_rn_bonus", 0.10),
    )
    rn_idx = blocs.index("RN")
    rec_idx = blocs.index("REC")
    left_center_indices = [blocs.index(b) for b in ("LFI", "SOC_ECO", "CEN") if b in blocs]
    lr_idx = blocs.index("LR")

    # Sample draw-level Front Républicain désistement propensity
    desist_left_cen_prob = rng.beta(7.8, 2.2, size=n_draws)  # mean ~0.78
    desist_lr_prob = rng.beta(5.0, 5.0, size=n_draws)        # mean ~0.50

    seat_counts = np.zeros((n_draws, n_blocs), dtype=int)
    circo_win_counts = np.zeros((n_circos, n_blocs), dtype=int)
    r1_winner_total = 0
    duel_total = 0
    tri_total = 0
    quad_total = 0

    for d in range(n_draws):
        s1_d = s1[d]
        ins_d = s1_inscrits[d]
        p_lc = float(desist_left_cen_prob[d])
        p_lr = float(desist_lr_prob[d])

        # Vectorize top rankings across 577 constituencies
        order_d = np.argsort(-s1_d, axis=1)  # (577, K)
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

        # Rule 2 & 3 & 4 for remaining constituencies
        for c_idx in np.where(~r1_win_mask)[0]:
            # Top 2 always qualify + anyone >= 12.5% of inscrits
            qualified = np.zeros(n_blocs, dtype=bool)
            qualified[top1[c_idx]] = True
            qualified[top2[c_idx]] = True
            qualified |= (ins_d[c_idx] >= 0.125)

            n_qual_pre = int(qualified.sum())
            if n_qual_pre >= 3:
                # Tactical withdrawal if RN or REC is in top 2
                rn_threat = (top1[c_idx] in (rn_idx, rec_idx)) or (top2[c_idx] in (rn_idx, rec_idx))
                if rn_threat:
                    # Check 3rd (and 4th) place qualified candidates
                    for rank_pos in range(2, n_blocs):
                        cand = int(order_d[c_idx, rank_pos])
                        if not qualified[cand]:
                            continue
                        if cand in left_center_indices and rng.random() < p_lc:
                            qualified[cand] = False
                        elif cand == lr_idx and rng.random() < p_lr:
                            qualified[cand] = False

            n_qual = int(qualified.sum())
            if n_qual == 2:
                duel_total += 1
            elif n_qual == 3:
                tri_total += 1
            else:
                quad_total += 1

            # Round 2 transfer
            q_indices = np.where(qualified)[0]
            sub_transfer = transfer_base[:, q_indices]  # (K, n_qual)
            row_sums = sub_transfer.sum(axis=1, keepdims=True)
            transfer_probs = sub_transfer / np.maximum(row_sums, 1e-8)

            # Own voters stay at 96% when candidate remains
            r2_votes = np.zeros(n_qual, dtype=float)
            for k_from in range(n_blocs):
                if qualified[k_from]:
                    q_pos = int(np.where(q_indices == k_from)[0][0])
                    r2_votes[q_pos] += s1_d[c_idx, k_from] * 0.96
                else:
                    # Non-qualifiers & withdrawn candidates transfer (with ~20% abstention)
                    r2_votes += s1_d[c_idx, k_from] * 0.80 * transfer_probs[k_from]

            # Slight Front Républicain turnout bonus in anti-RN duels
            if n_qual == 2 and (rn_idx in q_indices or rec_idx in q_indices):
                for pos_i, cand in enumerate(q_indices):
                    if cand not in (rn_idx, rec_idx):
                        r2_votes[pos_i] *= 1.02

            winner = int(q_indices[int(np.argmax(r2_votes))])
            seat_counts[d, winner] += 1
            circo_win_counts[c_idx, winner] += 1

    # Sanity check: exact 577 seats in every draw
    assert np.all(seat_counts.sum(axis=1) == n_circos)

    # Aggregate seat statistics per bloc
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
        # Compact 20-bin histogram over active range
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

    # Coalition majorities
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

    # Département breakdown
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
        },
        "departements": departements,
    }
