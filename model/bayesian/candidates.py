"""Hierarchical candidate-within-bloc & Luce-coupled Presidential simulation (2027 full field)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import yaml

from model.config import REFERENCE_DIR, ModelConfig, load_config


def load_candidates_registry(path: Path | None = None) -> dict[str, Any]:
    target = path or (REFERENCE_DIR / "candidates_2027.yaml")
    with target.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _extract_observed_candidate_stats(
    polls_df: pd.DataFrame,
    candidates: list[dict[str, Any]],
    half_life_days: float = 45.0,
) -> dict[str, dict[str, Any]]:
    """Aggregate recency-weighted candidate-level R1 polling averages & within-bloc shares."""
    stats: dict[str, dict[str, Any]] = {
        c["id"]: {"n_polls": 0, "raw_shares": [], "within_bloc_shares": [], "weights": []}
        for c in candidates
    }
    if polls_df.empty:
        return stats

    lookup: dict[str, str] = {}
    for c in candidates:
        lookup[c["name"].lower()] = c["id"]
        for al in c.get("aliases", []):
            lookup[str(al).lower()] = c["id"]

    r1 = polls_df[polls_df["election"] == "presidential_r1"] if "election" in polls_df.columns else polls_df
    if "candidate_shares" not in r1.columns:
        return stats

    if "mid_date" in r1.columns:
        dts = pd.to_datetime(r1["mid_date"], errors="coerce")
        max_dt = dts.max()
    else:
        dts = pd.Series([pd.NaT] * len(r1), index=r1.index)
        max_dt = pd.NaT

    cand_by_id = {c["id"]: c for c in candidates}
    for idx, row in r1.iterrows():
        raw_json = str(row.get("candidate_shares", "{}") or "{}")
        try:
            c_map = json.loads(raw_json)
        except Exception:
            continue
        if not isinstance(c_map, dict) or not c_map:
            continue

        row_dt = dts.loc[idx] if idx in dts.index else pd.NaT
        if pd.notna(row_dt) and pd.notna(max_dt):
            days_ago = max(0.0, float((max_dt - row_dt).days))
            w_rec = float(np.exp(-np.log(2.0) * days_ago / half_life_days))
        else:
            w_rec = 1.0

        bloc_totals: dict[str, float] = {}
        matched_in_row: dict[str, float] = {}
        for k_name, v_share in c_map.items():
            cid = lookup.get(str(k_name).strip().lower())
            if cid is None:
                low_k = str(k_name).strip().lower()
                for al_k, c_id in lookup.items():
                    if len(al_k) >= 4 and al_k in low_k:
                        cid = c_id
                        break
            if cid is not None and float(v_share) > 0:
                matched_in_row[cid] = matched_in_row.get(cid, 0.0) + float(v_share)
                bloc_id = cand_by_id[cid]["bloc"]
                bloc_totals[bloc_id] = bloc_totals.get(bloc_id, 0.0) + float(v_share)

        for cid, sh in matched_in_row.items():
            b_id = cand_by_id[cid]["bloc"]
            b_tot = bloc_totals.get(b_id, sh)
            stats[cid]["n_polls"] += 1
            stats[cid]["raw_shares"].append(sh)
            stats[cid]["within_bloc_shares"].append(sh / max(b_tot, 1e-4))
            stats[cid]["weights"].append(w_rec)

    return stats


def simulate_candidates_from_luce(
    u_elec_draws: np.ndarray,
    tracked_ids: tuple[str, ...],
    r2_pair_summary: dict[str, dict[str, Any]],
    polls_df: pd.DataFrame,
    config: ModelConfig | None = None,
    candidates_path: Path | None = None,
    random_seed: int = 202705,
) -> dict[str, Any]:
    """Simulate Presidential R1 & R2 directly from PyMC Luce Election Day utilities + R2 Pair Model.

    For each draw d:
      1. Sample candidate entry/nomination respecting `exclusive_groups`.
      2. Compute Round 1 shares via Luce softmax over ONLY the active candidates (+ 'other').
      3. Determine Top-2 finalists (a, b) and simulate Round 2 using the hierarchical R2 pair
         posterior (`mean_share_c1`, `sd_share_c1`).
      4. Aggregate candidate R1 draws to 8 canonical blocs and record bloc-level win draws.
    """
    cfg = config or load_config()
    reg = load_candidates_registry(candidates_path)
    all_cands: list[dict[str, Any]] = reg["candidates"]
    cand_by_id = {c["id"]: c for c in all_cands}
    exclusive_groups: dict[str, list[str]] = reg.get("exclusive_groups", {})
    blocs = cfg.bloc_ids
    bloc_color = {b.id: b.color for b in cfg.blocs}
    bloc_idx_map = {b: i for i, b in enumerate(blocs)}

    n_draws = u_elec_draws.shape[0]
    n_cands = len(all_cands)
    rng = np.random.default_rng(random_seed)

    id_to_idx = {c["id"]: i for i, c in enumerate(all_cands)}
    tracked_map = {cid: i for i, cid in enumerate(tracked_ids)}
    exclusive_member_ids = {cid for grp in exclusive_groups.values() for cid in grp}
    obs_stats = _extract_observed_candidate_stats(polls_df, all_cands)

    # Map untracked minor candidates to fixed relative utility offsets below 'other'
    full_u_draws = np.zeros((n_draws, n_cands), dtype=float)
    for i, c in enumerate(all_cands):
        cid = c["id"]
        if cid in tracked_map:
            full_u_draws[:, i] = u_elec_draws[:, tracked_map[cid]]
        else:
            # Anchor untracked minor candidates gently to their prior share relative to 'other'
            est_u = np.log(max(0.008, float(c["within_bloc_prior_share"]) * 0.03) / 0.025)
            full_u_draws[:, i] = rng.normal(est_u, 0.25, size=n_draws)

    cand_shares = np.zeros((n_draws, n_cands), dtype=float)
    active_mask = np.zeros((n_draws, n_cands), dtype=bool)
    first_counts = np.zeros(n_cands, dtype=int)
    r2_counts = np.zeros(n_cands, dtype=int)
    win_counts = np.zeros(n_cands, dtype=int)

    bloc_r1_draws = np.zeros((n_draws, len(blocs)), dtype=float)
    bloc_first_counts = np.zeros(len(blocs), dtype=int)
    bloc_r2_counts = np.zeros(len(blocs), dtype=int)
    bloc_win_counts = np.zeros(len(blocs), dtype=int)
    winner_bloc_draws = np.zeros(n_draws, dtype=int)
    pair_occ_counts: dict[tuple[str, str], int] = {}

    for d in range(n_draws):
        act = np.zeros(n_cands, dtype=bool)
        for grp_members in exclusive_groups.values():
            valid_members = [m for m in grp_members if m in id_to_idx]
            if not valid_members:
                continue
            probs = np.array([float(all_cands[id_to_idx[m]]["entry_prob"]) for m in valid_members], dtype=float)
            probs /= max(probs.sum(), 1e-8)
            chosen = rng.choice(valid_members, p=probs)
            act[id_to_idx[chosen]] = True

        for i, c in enumerate(all_cands):
            if c["id"] in exclusive_member_ids:
                continue
            if rng.random() < float(c["entry_prob"]):
                act[i] = True

        # Ensure major blocs field at least one candidate
        for b_id in ("RN", "LFI", "SOC_ECO", "CEN", "LR"):
            b_cands = [i for i, c in enumerate(all_cands) if c["bloc"] == b_id]
            if b_cands and not any(act[i] for i in b_cands):
                best = max(b_cands, key=lambda idx: float(all_cands[idx]["entry_prob"]))
                act[best] = True

        active_mask[d] = act

        # Luce Softmax over active candidates + 'other' (u=0)
        u_d = np.where(act, full_u_draws[d], -1e6)
        u_with_other = np.append(u_d, 0.0)
        u_with_other -= u_with_other.max()
        exp_u = np.exp(u_with_other)
        probs_d = exp_u / exp_u.sum()
        raw_shares_d = probs_d[:-1].copy()
        other_share_d = float(probs_d[-1])

        # Probabilistic late-campaign tactical voting (vote utile) consolidation within camps
        # Calibrated to 2012/2017/2022 final-month swings (Beta(2.2, 6.8), mean ~0.24)
        vu_strength = float(rng.beta(2.2, 6.8))
        for camp_blocs in (("EXG", "LFI", "SOC_ECO"), ("CEN", "LR"), ("RN", "REC")):
            camp_idxs = [i for i, c in enumerate(all_cands) if act[i] and c["bloc"] in camp_blocs]
            if len(camp_idxs) < 2:
                continue
            leader = max(camp_idxs, key=lambda idx: raw_shares_d[idx])
            leader_sh = float(raw_shares_d[leader])
            if leader_sh < 0.12:
                continue
            shifted_total = 0.0
            for idx in camp_idxs:
                if idx == leader:
                    continue
                s_i = float(raw_shares_d[idx])
                if s_i < 0.10 and leader_sh > s_i * 1.4:
                    frac = vu_strength * max(0.0, (0.10 - s_i) / 0.10)
                    delta = min(s_i * frac, max(0.0, s_i - 0.005))
                    raw_shares_d[idx] -= delta
                    shifted_total += delta
            raw_shares_d[leader] += shifted_total

        cand_shares[d] = raw_shares_d

        # Aggregate to canonical 8 blocs
        for i, c in enumerate(all_cands):
            bloc_r1_draws[d, bloc_idx_map[c["bloc"]]] += cand_shares[d, i]
        bloc_r1_draws[d, bloc_idx_map["EXG"]] += other_share_d * 0.40
        bloc_r1_draws[d, bloc_idx_map["DIV"]] += other_share_d * 0.60
        bloc_r1_draws[d] /= max(bloc_r1_draws[d].sum(), 1e-8)

        # Top-2 candidates & Hierarchical R2 Pair outcome
        order = np.argsort(-cand_shares[d])
        a, b = int(order[0]), int(order[1])
        first_counts[a] += 1
        r2_counts[a] += 1
        r2_counts[b] += 1

        ba = bloc_idx_map[all_cands[a]["bloc"]]
        bb = bloc_idx_map[all_cands[b]["bloc"]]
        bloc_first_counts[ba] += 1
        bloc_r2_counts[ba] += 1
        if bb != ba:
            bloc_r2_counts[bb] += 1

        cid_a, cid_b = all_cands[a]["id"], all_cands[b]["id"]
        c1, c2 = (cid_a, cid_b) if cid_a < cid_b else (cid_b, cid_a)
        pair_occ_counts[(c1, c2)] = pair_occ_counts.get((c1, c2), 0) + 1

        p_info = r2_pair_summary.get(f"{c1}__{c2}")
        if p_info is not None:
            sh_c1 = float(np.clip(rng.normal(p_info["mean_share_c1"], p_info["sd_share_c1"]), 0.10, 0.90))
        else:
            sh_c1 = 0.50

        winner_cid = c1 if sh_c1 >= 0.50 else c2
        w_idx = id_to_idx[winner_cid]
        win_counts[w_idx] += 1
        w_bloc_idx = bloc_idx_map[all_cands[w_idx]["bloc"]]
        bloc_win_counts[w_bloc_idx] += 1
        winner_bloc_draws[d] = w_bloc_idx

    # Candidate summary
    cand_rows: list[dict[str, Any]] = []
    for i, c in enumerate(all_cands):
        col = cand_shares[:, i]
        act_col = active_mask[:, i]
        cond_col = col[act_col] if act_col.any() else col
        st = obs_stats[c["id"]]
        if st["n_polls"] > 0:
            w_arr = np.asarray(st["weights"], dtype=float)
            rs_arr = np.asarray(st["raw_shares"], dtype=float)
            polled_mean = round(float(np.sum(w_arr * rs_arr) / max(np.sum(w_arr), 1e-8)), 4)
        else:
            polled_mean = None

        cand_rows.append(
            {
                "id": c["id"],
                "name": c["name"],
                "party": c["party"],
                "bloc": c["bloc"],
                "color": bloc_color.get(c["bloc"], "#64748b"),
                "ideology": float(c["ideology"]),
                "entry_prob": round(float(np.mean(act_col)), 4),
                "n_polls_observed": st["n_polls"],
                "polled_mean": polled_mean,
                "cond_r1_median": round(float(np.median(cond_col)), 4),
                "cond_r1_q05": round(float(np.quantile(cond_col, 0.05)), 4),
                "cond_r1_q95": round(float(np.quantile(cond_col, 0.95)), 4),
                "uncond_r1_median": round(float(np.median(col)), 4),
                "prob_first": round(float(first_counts[i] / n_draws), 4),
                "prob_r2": round(float(r2_counts[i] / n_draws), 4),
                "prob_win": round(float(win_counts[i] / n_draws), 4),
            }
        )
    cand_rows.sort(key=lambda r: (r["prob_win"], r["prob_r2"], r["cond_r1_median"]), reverse=True)

    # Bloc-level R1 & Win summary
    r1_summary: list[dict[str, Any]] = []
    for k, b_meta in enumerate(cfg.blocs):
        col = bloc_r1_draws[:, k]
        r1_summary.append(
            {
                "bloc": b_meta.id,
                "name": b_meta.name,
                "short_name": b_meta.short_name,
                "color": b_meta.color,
                "mean": round(float(np.mean(col)), 4),
                "median": round(float(np.median(col)), 4),
                "q05": round(float(np.quantile(col, 0.05)), 4),
                "q25": round(float(np.quantile(col, 0.25)), 4),
                "q75": round(float(np.quantile(col, 0.75)), 4),
                "q95": round(float(np.quantile(col, 0.95)), 4),
                "prob_first": round(float(bloc_first_counts[k] / n_draws), 4),
                "prob_r2": round(float(bloc_r2_counts[k] / n_draws), 4),
                "prob_win": round(float(bloc_win_counts[k] / n_draws), 4),
            }
        )

    # Top candidate-level R2 matchups (and bloc pairs)
    top_pairs = sorted(pair_occ_counts.items(), key=lambda kv: kv[1], reverse=True)[:10]
    r2_matchups: list[dict[str, Any]] = []
    for (c1, c2), occ in top_pairs:
        p_info = r2_pair_summary.get(f"{c1}__{c2}", {"mean_share_c1": 0.5, "sd_share_c1": 0.05, "n_polls": 0})
        mean_c1 = float(p_info["mean_share_c1"])
        sd_c1 = float(p_info["sd_share_c1"])
        sim_c1 = np.clip(rng.normal(mean_c1, sd_c1, size=2000), 0.15, 0.85)
        r2_matchups.append(
            {
                "candidate_a": cand_by_id[c1]["name"],
                "candidate_b": cand_by_id[c2]["name"],
                "bloc_a": cand_by_id[c1]["bloc"],
                "bloc_b": cand_by_id[c2]["bloc"],
                "n_r2_polls": int(p_info.get("n_polls", 0)),
                "prob_matchup": round(float(occ / n_draws), 4),
                "prob_a_wins": round(float(np.mean(sim_c1 >= 0.50)), 4),
                "prob_b_wins": round(float(np.mean(sim_c1 < 0.50)), 4),
                "a_share_median": round(float(np.median(sim_c1)), 4),
                "a_share_q05": round(float(np.quantile(sim_c1, 0.05)), 4),
                "a_share_q95": round(float(np.quantile(sim_c1, 0.95)), 4),
            }
        )

    # Track mean vote utile strength actually sampled via analytical prior expectation
    vote_utile_mean = round(2.2 / (2.2 + 6.8), 3)

    # Compact simulator payload with 500 thinned, 3-decimal quantized exact posterior draws
    sim_indices: list[int] = []
    sim_candidates = []
    for i, c in enumerate(all_cands):
        if c["id"] in tracked_map or float(c["entry_prob"]) >= 0.25:
            sim_indices.append(i)
            sim_candidates.append(
                {
                    "id": c["id"],
                    "name": c["name"],
                    "party": c["party"],
                    "bloc": c["bloc"],
                    "color": bloc_color.get(c["bloc"], "#64748b"),
                    "u_mean": round(float(np.mean(full_u_draws[:, i])), 4),
                    "u_sd": round(float(np.std(full_u_draws[:, i])), 4),
                    "entry_prob": round(float(c["entry_prob"]), 3),
                    "default_active": c["id"] in {"le_pen", "melenchon", "glucksmann", "tondelier", "roussel", "philippe", "lisnard", "zemmour", "villepin", "arthaud"},
                }
            )

    sim_id_set = {sc["id"] for sc in sim_candidates}
    filtered_excl = {
        grp_name: [cid for cid in members if cid in sim_id_set]
        for grp_name, members in exclusive_groups.items()
    }
    filtered_excl = {k: v for k, v in filtered_excl.items() if len(v) >= 2}

    n_export = min(500, n_draws)
    thin_idx = np.linspace(0, n_draws - 1, num=n_export, dtype=int)
    u_draws_export = np.round(full_u_draws[thin_idx][:, sim_indices], 3).tolist()
    entry_probs_export = {sc["id"]: sc["entry_prob"] for sc in sim_candidates}

    return {
        "n_candidates": len(cand_rows),
        "n_draws": n_draws,
        "vote_utile_mean": vote_utile_mean,
        "candidates": cand_rows,
        "r1_summary": r1_summary,
        "r2_matchups": r2_matchups,
        "winner_draws": winner_bloc_draws,
        "bloc_r1_draws": bloc_r1_draws,
        "simulator": {
            "candidates": sim_candidates,
            "r2_pairs": r2_pair_summary,
            "n_draws": n_export,
            "u_draws": u_draws_export,
            "entry_probs": entry_probs_export,
            "exclusive_groups": filtered_excl,
            "vote_utile_mean": vote_utile_mean,
        },
    }


def simulate_candidates(
    r1_draws: np.ndarray,
    polls_df: pd.DataFrame,
    r2_posterior_params: dict[str, np.ndarray] | None = None,
    config: ModelConfig | None = None,
    candidates_path: Path | None = None,
    random_seed: int = 202705,
) -> dict[str, Any]:
    """Backward-compatible bloc-to-candidate simulator for tests that pass bloc r1_draws."""
    cfg = config or load_config()
    reg = load_candidates_registry(candidates_path)
    candidates: list[dict[str, Any]] = reg["candidates"]
    exclusive_groups: dict[str, list[str]] = reg.get("exclusive_groups", {})
    blocs = cfg.bloc_ids
    bloc_color = {b.id: b.color for b in cfg.blocs}
    n_draws, _ = r1_draws.shape
    n_cands = len(candidates)
    rng = np.random.default_rng(random_seed)

    id_to_idx = {c["id"]: i for i, c in enumerate(candidates)}
    exclusive_member_ids = {cid for grp in exclusive_groups.values() for cid in grp}

    obs_stats = _extract_observed_candidate_stats(polls_df, candidates)
    within_weights = np.zeros(n_cands, dtype=float)
    for i, c in enumerate(candidates):
        st = obs_stats[c["id"]]
        prior_w = float(c["within_bloc_prior_share"])
        if st["n_polls"] > 0:
            w_arr = np.asarray(st["weights"], dtype=float)
            wb_arr = np.asarray(st["within_bloc_shares"], dtype=float)
            emp_w = float(np.sum(w_arr * wb_arr) / max(np.sum(w_arr), 1e-8))
            eff_n = float(np.sum(w_arr))
            alpha = eff_n / (eff_n + 4.0)
            within_weights[i] = alpha * emp_w + (1.0 - alpha) * prior_w
        else:
            within_weights[i] = prior_w

    bloc_to_cands: dict[str, list[int]] = {b: [] for b in blocs}
    for i, c in enumerate(candidates):
        bloc_to_cands[c["bloc"]].append(i)

    if r2_posterior_params is not None:
        fr_samples = np.asarray(r2_posterior_params["fr_strength"], dtype=float)
        temp_samples = np.asarray(r2_posterior_params["r2_temp"], dtype=float)
        if len(fr_samples) != n_draws:
            idx_r = rng.integers(0, len(fr_samples), size=n_draws)
            fr_samples = fr_samples[idx_r]
            temp_samples = temp_samples[idx_r]
    else:
        fr_samples = np.clip(rng.normal(0.11, 0.04, size=n_draws), 0.0, 0.25)
        temp_samples = np.full(n_draws, 0.24, dtype=float)

    ideol = np.array([float(c["ideology"]) for c in candidates], dtype=float)
    is_far_right = np.array([c["bloc"] in ("RN", "REC") for c in candidates], dtype=bool)
    is_anti_rn = np.array([c["bloc"] in ("SOC_ECO", "CEN", "LR") for c in candidates], dtype=bool)
    is_lfi = np.array([c["bloc"] == "LFI" for c in candidates], dtype=bool)
    r2_noise = rng.normal(0.0, 0.015, size=n_draws)

    cand_shares = np.zeros((n_draws, n_cands), dtype=float)
    active_mask = np.zeros((n_draws, n_cands), dtype=bool)
    first_counts = np.zeros(n_cands, dtype=int)
    r2_counts = np.zeros(n_cands, dtype=int)
    win_counts = np.zeros(n_cands, dtype=int)

    for d in range(n_draws):
        act = np.zeros(n_cands, dtype=bool)
        for grp_members in exclusive_groups.values():
            valid_members = [m for m in grp_members if m in id_to_idx]
            if not valid_members:
                continue
            probs = np.array([float(candidates[id_to_idx[m]]["entry_prob"]) for m in valid_members], dtype=float)
            probs /= max(probs.sum(), 1e-8)
            chosen = rng.choice(valid_members, p=probs)
            act[id_to_idx[chosen]] = True

        for i, c in enumerate(candidates):
            if c["id"] in exclusive_member_ids:
                continue
            if rng.random() < float(c["entry_prob"]):
                act[i] = True

        for b_id, idx_list in bloc_to_cands.items():
            if idx_list and not any(act[idx] for idx in idx_list):
                best_idx = max(idx_list, key=lambda idx: float(candidates[idx]["entry_prob"]))
                act[best_idx] = True

        active_mask[d] = act

        for k_b, b_id in enumerate(blocs):
            b_share = float(r1_draws[d, k_b])
            act_cands = [idx for idx in bloc_to_cands[b_id] if act[idx]]
            if len(act_cands) == 1:
                cand_shares[d, act_cands[0]] = b_share
            elif len(act_cands) > 1:
                w = np.maximum(within_weights[act_cands], 0.02)
                w = w / w.sum()
                split = rng.dirichlet(w * 20.0)
                for pos, c_idx in enumerate(act_cands):
                    cand_shares[d, c_idx] = b_share * float(split[pos])

        order = np.argsort(-cand_shares[d])
        a, b = int(order[0]), int(order[1])
        first_counts[a] += 1
        r2_counts[a] += 1
        r2_counts[b] += 1

        temp_d = max(float(temp_samples[d]), 0.05)
        fr_d = float(fr_samples[d])
        d_a = np.abs(ideol - ideol[a])
        d_b = np.abs(ideol - ideol[b])
        logit_a = -d_a / temp_d
        logit_b = -d_b / temp_d

        if is_far_right[a] and not is_far_right[b]:
            logit_b = logit_b + np.where(is_anti_rn, fr_d * 2.5, np.where(is_lfi, fr_d * 1.25, 0.0))
        elif is_far_right[b] and not is_far_right[a]:
            logit_a = logit_a + np.where(is_anti_rn, fr_d * 2.5, np.where(is_lfi, fr_d * 1.25, 0.0))

        p_a = 1.0 / (1.0 + np.exp(-np.clip(logit_a - logit_b, -20.0, 20.0)))
        min_d = np.minimum(d_a, d_b)
        ret = np.clip(0.94 - 0.22 * (min_d / 0.45), 0.40, 0.95)

        w_a = ret * p_a
        w_b = ret * (1.0 - p_a)
        w_a[a], w_b[a] = 0.95, 0.01
        w_a[b], w_b[b] = 0.01, 0.95

        v_a = float(np.dot(cand_shares[d], w_a))
        v_b = float(np.dot(cand_shares[d], w_b))
        share_a = v_a / max(v_a + v_b, 1e-8) + float(r2_noise[d])
        win_counts[a if share_a >= 0.5 else b] += 1

    summary_rows: list[dict[str, Any]] = []
    for i, c in enumerate(candidates):
        col = cand_shares[:, i]
        act_col = active_mask[:, i]
        cond_col = col[act_col] if act_col.any() else col
        st = obs_stats[c["id"]]
        if st["n_polls"] > 0:
            w_arr = np.asarray(st["weights"], dtype=float)
            rs_arr = np.asarray(st["raw_shares"], dtype=float)
            polled_mean = round(float(np.sum(w_arr * rs_arr) / max(np.sum(w_arr), 1e-8)), 4)
        else:
            polled_mean = None

        summary_rows.append(
            {
                "id": c["id"],
                "name": c["name"],
                "party": c["party"],
                "bloc": c["bloc"],
                "color": bloc_color.get(c["bloc"], "#64748b"),
                "ideology": float(c["ideology"]),
                "entry_prob": round(float(np.mean(act_col)), 4),
                "n_polls_observed": st["n_polls"],
                "polled_mean": polled_mean,
                "cond_r1_median": round(float(np.median(cond_col)), 4),
                "cond_r1_q05": round(float(np.quantile(cond_col, 0.05)), 4),
                "cond_r1_q95": round(float(np.quantile(cond_col, 0.95)), 4),
                "uncond_r1_median": round(float(np.median(col)), 4),
                "prob_first": round(float(first_counts[i] / n_draws), 4),
                "prob_r2": round(float(r2_counts[i] / n_draws), 4),
                "prob_win": round(float(win_counts[i] / n_draws), 4),
            }
        )

    summary_rows.sort(key=lambda r: (r["prob_win"], r["prob_r2"], r["cond_r1_median"]), reverse=True)
    return {"n_candidates": len(summary_rows), "n_draws": n_draws, "candidates": summary_rows}
