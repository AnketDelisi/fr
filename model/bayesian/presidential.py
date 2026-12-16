"""Presidential Round 1 & Round 2 simulation with bloc-to-bloc vote transfers (report de voix)."""

from __future__ import annotations

from typing import Any
import numpy as np

from model.config import ModelConfig, load_config


def _compute_pairwise_transfer_weights(
    blocs: tuple[str, ...],
    idx_a: int,
    idx_b: int,
    config: ModelConfig,
    fr_bonus: float,
    temperature: float = 0.22,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (weight_to_a, weight_to_b) for every R1 bloc when a faces b in Round 2."""
    pos = np.array([config.ideological_positions[b] for b in blocs], dtype=float)
    bloc_a, bloc_b = blocs[idx_a], blocs[idx_b]
    base_abstention = config.turnout_retention_matrix.get("abstention_base", 0.22)

    d_a = np.abs(pos - pos[idx_a])
    d_b = np.abs(pos - pos[idx_b])

    # Softmax preference between candidate A and B based on ideological distance
    logit_a = -d_a / temperature
    logit_b = -d_b / temperature

    # Front Républicain effect against RN / REC
    far_right = {"RN", "REC"}
    anti_rn_blocs = {"SOC_ECO", "CEN", "LR"}
    if bloc_a in far_right and bloc_b not in far_right:
        for k, bk in enumerate(blocs):
            if bk in anti_rn_blocs:
                logit_b[k] += fr_bonus * 2.8
            elif bk == "LFI":
                logit_b[k] += fr_bonus * 1.4
    elif bloc_b in far_right and bloc_a not in far_right:
        for k, bk in enumerate(blocs):
            if bk in anti_rn_blocs:
                logit_a[k] += fr_bonus * 2.8
            elif bk == "LFI":
                logit_a[k] += fr_bonus * 1.4

    exp_a = np.exp(logit_a)
    exp_b = np.exp(logit_b)
    p_a_given_vote = exp_a / (exp_a + exp_b)
    p_b_given_vote = 1.0 - p_a_given_vote

    # Voters farther from both finalists abstain more; finalists' own voters retain ~94%
    min_dist = np.minimum(d_a, d_b)
    turnout_retention = np.clip(0.94 - base_abstention * (min_dist / 0.45), 0.35, 0.95)
    # LFI voters abstain slightly more in RN vs CEN/LR matchups
    if (bloc_a == "RN" and bloc_b in {"CEN", "LR"}) or (bloc_b == "RN" and bloc_a in {"CEN", "LR"}):
        lfi_idx = blocs.index("LFI")
        turnout_retention[lfi_idx] = min(turnout_retention[lfi_idx], 0.56)

    w_a = turnout_retention * p_a_given_vote
    w_b = turnout_retention * p_b_given_vote

    # Finalists keep their own R1 voters strongly
    w_a[idx_a], w_b[idx_a] = 0.95, 0.01
    w_a[idx_b], w_b[idx_b] = 0.01, 0.95
    return w_a, w_b


def simulate_presidential(
    r1_draws: np.ndarray,
    config: ModelConfig | None = None,
    random_seed: int = 2027,
) -> dict[str, Any]:
    """Simulate Presidential R1 outcomes and R2 matchups across posterior draws.

    Args:
        r1_draws: Array of shape (n_draws, K) summing to 1.0 across blocs.
    """
    cfg = config or load_config()
    blocs = cfg.bloc_ids
    n_draws, n_blocs = r1_draws.shape
    rng = np.random.default_rng(random_seed)

    # Round 1 rankings per draw
    order = np.argsort(-r1_draws, axis=1)
    first_place = order[:, 0]
    second_place = order[:, 1]

    r1_summary: list[dict[str, Any]] = []
    for k, bloc in enumerate(cfg.blocs):
        col = r1_draws[:, k]
        prob_1st = float(np.mean(first_place == k))
        prob_r2 = float(np.mean((first_place == k) | (second_place == k)))
        r1_summary.append(
            {
                "bloc": bloc.id,
                "name": bloc.name,
                "short_name": bloc.short_name,
                "color": bloc.color,
                "mean": round(float(np.mean(col)), 4),
                "median": round(float(np.median(col)), 4),
                "q05": round(float(np.quantile(col, 0.05)), 4),
                "q25": round(float(np.quantile(col, 0.25)), 4),
                "q75": round(float(np.quantile(col, 0.75)), 4),
                "q95": round(float(np.quantile(col, 0.95)), 4),
                "prob_first": round(prob_1st, 4),
                "prob_r2": round(prob_r2, 4),
            }
        )

    # Round 2 overall win probabilities (simulate actual R2 of top-2 per draw)
    win_counts = np.zeros(n_blocs, dtype=int)
    fr_base = cfg.turnout_retention_matrix.get("front_republicain_anti_rn_bonus", 0.10)
    fr_samples = np.clip(rng.normal(fr_base, 0.04, size=n_draws), 0.0, 0.25)
    r2_noise = rng.normal(0.0, 0.015, size=n_draws)

    # Cache static weights per ordered pair (a, b) and perturb by draw-specific fr_samples
    for d in range(n_draws):
        a = int(first_place[d])
        b = int(second_place[d])
        w_a, w_b = _compute_pairwise_transfer_weights(blocs, a, b, cfg, float(fr_samples[d]))
        v_a = float(np.dot(r1_draws[d], w_a))
        v_b = float(np.dot(r1_draws[d], w_b))
        share_a = v_a / max(v_a + v_b, 1e-8) + float(r2_noise[d])
        winner = a if share_a >= 0.5 else b
        win_counts[winner] += 1

    win_probs = win_counts / n_draws
    for k, entry in enumerate(r1_summary):
        entry["prob_win"] = round(float(win_probs[k]), 4)

    # Compute key pairwise R2 matchups across all posterior draws
    top_contenders = [
        entry["bloc"]
        for entry in sorted(r1_summary, key=lambda x: x["prob_r2"], reverse=True)[:5]
    ]
    matchups: list[dict[str, Any]] = []
    for i in range(len(top_contenders)):
        for j in range(i + 1, len(top_contenders)):
            b_a = top_contenders[i]
            b_b = top_contenders[j]
            idx_a, idx_b = blocs.index(b_a), blocs.index(b_b)
            shares_a = np.empty(n_draws, dtype=float)
            for d in range(n_draws):
                w_a, w_b = _compute_pairwise_transfer_weights(blocs, idx_a, idx_b, cfg, float(fr_samples[d]))
                v_a = float(np.dot(r1_draws[d], w_a))
                v_b = float(np.dot(r1_draws[d], w_b))
                shares_a[d] = np.clip(v_a / max(v_a + v_b, 1e-8) + float(r2_noise[d]), 0.15, 0.85)
            prob_occ = float(
                np.mean(
                    ((first_place == idx_a) & (second_place == idx_b))
                    | ((first_place == idx_b) & (second_place == idx_a))
                )
            )
            matchups.append(
                {
                    "bloc_a": b_a,
                    "bloc_b": b_b,
                    "prob_matchup": round(prob_occ, 4),
                    "prob_a_wins": round(float(np.mean(shares_a >= 0.5)), 4),
                    "prob_b_wins": round(float(np.mean(shares_a < 0.5)), 4),
                    "a_share_median": round(float(np.median(shares_a)), 4),
                    "a_share_q05": round(float(np.quantile(shares_a, 0.05)), 4),
                    "a_share_q95": round(float(np.quantile(shares_a, 0.95)), 4),
                }
            )

    matchups.sort(key=lambda m: m["prob_matchup"], reverse=True)

    return {
        "r1_summary": r1_summary,
        "r2_matchups": matchups,
    }
