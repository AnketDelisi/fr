"""Ecological-inference Round 2 vote transfers (report de voix) for duels and triangulaires."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np

from model.config import REFERENCE_DIR, ModelConfig, load_config


def load_ei_transfers(path: Path | None = None) -> dict[str, Any]:
    target = path or (REFERENCE_DIR / "r2_transfers_ei.json")
    with target.open("r", encoding="utf-8") as f:
        return json.load(f)


def compute_legislative_r2_votes(
    s1_vec: np.ndarray,
    qualified_mask: np.ndarray,
    blocs: tuple[str, ...],
    config: ModelConfig,
    ei_config: dict[str, Any],
    fr_draw_shift: float = 0.0,
    temperature: float = 0.24,
) -> tuple[np.ndarray, int]:
    """Compute Round 2 vote totals across qualified candidates using EI transfer matrices.

    Separately handles:
      - Anti-RN/REC duels (using 2022/2024 commune-level EI retention & anti-RN share)
      - General duels (e.g. Left vs Centre/Right)
      - Triangulaires / Quadrangulaires (with lower non-finalist abstention)
    Returns (r2_votes_for_qualified, winner_bloc_idx).
    """
    q_indices = np.where(qualified_mask)[0]
    n_qual = len(q_indices)
    n_blocs = len(blocs)
    pos = np.array([config.ideological_positions[b] for b in blocs], dtype=float)
    rn_set = {blocs.index("RN"), blocs.index("REC")}

    is_anti_rn_duel = (
        n_qual == 2
        and ((q_indices[0] in rn_set) != (q_indices[1] in rn_set))
    )

    r2_votes = np.zeros(n_qual, dtype=float)

    if is_anti_rn_duel:
        anti_rn_cfg = ei_config["duel_anti_rn"]
        abst_map = anti_rn_cfg["abstention_rate_non_finalist"]
        share_map = anti_rn_cfg["anti_rn_share_among_voters"]
        rn_qpos = 0 if q_indices[0] in rn_set else 1
        opp_qpos = 1 - rn_qpos

        for k_from in range(n_blocs):
            v = float(s1_vec[k_from])
            if qualified_mask[k_from]:
                qpos = 0 if q_indices[0] == k_from else 1
                r2_votes[qpos] += v * 0.96
            else:
                b_name = blocs[k_from]
                abst = float(abst_map.get(b_name, 0.30))
                p_anti = float(np.clip(share_map.get(b_name, 0.60) + fr_draw_shift, 0.05, 0.96))
                active_v = v * (1.0 - abst)
                r2_votes[opp_qpos] += active_v * p_anti
                r2_votes[rn_qpos] += active_v * (1.0 - p_anti)
    else:
        if n_qual == 2:
            abst_base = float(ei_config["duel_general"]["abstention_rate_non_finalist"])
        else:
            abst_base = float(ei_config["triangulaire"]["abstention_rate_non_finalist"])
        own_ret = float(ei_config["triangulaire"]["own_candidate_retention"])

        # Ideological affinity across remaining qualified candidates
        q_pos = pos[q_indices]  # (n_qual,)
        dist = np.abs(pos[:, None] - q_pos[None, :])
        affinity = np.exp(-dist / temperature)
        # If RN/REC voters face Left vs Centre/Right, they lean toward Centre/Right
        if n_qual == 2 and (q_indices[0] not in rn_set) and (q_indices[1] not in rn_set):
            bonus = float(ei_config["duel_general"].get("rn_rec_to_right_or_center_bonus", 0.15))
            rightmost_qpos = int(np.argmax(q_pos))
            for k_rn in rn_set:
                affinity[k_rn, rightmost_qpos] *= (1.0 + bonus)

        transfer_probs = affinity / np.maximum(affinity.sum(axis=1, keepdims=True), 1e-8)

        for k_from in range(n_blocs):
            v = float(s1_vec[k_from])
            if qualified_mask[k_from]:
                qpos = int(np.where(q_indices == k_from)[0][0])
                r2_votes[qpos] += v * own_ret
            else:
                r2_votes += v * (1.0 - abst_base) * transfer_probs[k_from]

    winner = int(q_indices[int(np.argmax(r2_votes))])
    return r2_votes, winner
