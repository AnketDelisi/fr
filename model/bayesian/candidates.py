"""Hierarchical candidate-within-bloc Presidential simulation (2027 full field)."""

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

    # Build lookup from canonical surname/alias -> candidate id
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


def simulate_candidates(
    r1_draws: np.ndarray,
    polls_df: pd.DataFrame,
    r2_posterior_params: dict[str, np.ndarray] | None = None,
    config: ModelConfig | None = None,
    candidates_path: Path | None = None,
    random_seed: int = 202705,
) -> dict[str, Any]:
    """Simulate Round 1 & Round 2 outcomes for every individual 2027 candidate.

    Couples the PyMC bloc-level Election Day posterior draws `(N_draws, K)` with
    candidate nomination/entry probabilities, mutually-exclusive primaries,
    within-bloc vote-splitting (Dirichlet shrunk toward observed polls + prior),
    and candidate-specific Round 2 ideological transfers.
    """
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

    # Group candidate indices by bloc
    bloc_to_cands: dict[str, list[int]] = {b: [] for b in blocs}
    for i, c in enumerate(candidates):
        bloc_to_cands[c["bloc"]].append(i)

    # Round 2 transfer parameters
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
        # 1. Draw candidate entry / nomination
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

        # Ensure every bloc with candidates has at least 1 active candidate in draw d
        for b_id, idx_list in bloc_to_cands.items():
            if idx_list and not any(act[idx] for idx in idx_list):
                best_idx = max(idx_list, key=lambda idx: float(candidates[idx]["entry_prob"]))
                act[best_idx] = True

        active_mask[d] = act

        # 2. Allocate bloc vote share across active candidates in that bloc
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

        # 3. Top-2 R1 & R2 simulation at candidate level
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

    # Summarize per candidate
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
    return {
        "n_candidates": len(summary_rows),
        "n_draws": n_draws,
        "candidates": summary_rows,
    }
