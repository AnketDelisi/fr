"""Joint Presidential -> Legislative coattails (effet d'entraînement) & cohabitation model."""

from __future__ import annotations

from typing import Any
import numpy as np

from model.bayesian.legislative import simulate_legislative_577
from model.config import ModelConfig, load_config


# Allied parliamentary coalition blocs for each potential Presidential winner
ALIGNED_COALITION_MAP: dict[str, tuple[str, ...]] = {
    "EXG": ("EXG", "LFI", "SOC_ECO"),
    "LFI": ("EXG", "LFI", "SOC_ECO"),
    "SOC_ECO": ("EXG", "LFI", "SOC_ECO"),
    "CEN": ("CEN", "LR"),
    "LR": ("CEN", "LR"),
    "RN": ("RN", "REC"),
    "REC": ("RN", "REC"),
    "DIV": ("DIV", "CEN"),
}


def simulate_joint_coattails(
    pres_winner_draws: np.ndarray,
    leg_r1_draws: np.ndarray,
    config: ModelConfig | None = None,
    constituency_data: dict[str, Any] | None = None,
    mrp_alr_offsets: np.ndarray | None = None,
    random_seed: int = 202707,
) -> dict[str, Any]:
    """Couple Presidential R2 winner -> Legislative R1 coattail boost -> 577-seat outcomes.

    In French Fifth Republic elections, the newly elected President's bloc receives
    a post-election honeymoon / bandwagon boost (*effet d'entraînement*) in the
    subsequent June legislative elections.
    """
    cfg = config or load_config()
    blocs = cfg.bloc_ids
    n_draws, n_blocs = leg_r1_draws.shape
    rng = np.random.default_rng(random_seed)

    # Align draw counts if Presidential and Legislative had different draw counts
    if len(pres_winner_draws) != n_draws:
        idx = rng.integers(0, len(pres_winner_draws), size=n_draws)
        winner_draws = pres_winner_draws[idx]
    else:
        winner_draws = pres_winner_draws

    # Coattail boost in log-odds (~ +2.5pp to +4pp for President's bloc, with uncertainty)
    coattail_alr = np.clip(rng.normal(0.18, 0.06, size=n_draws), 0.02, 0.35)
    log_leg = np.log(np.clip(leg_r1_draws, 1e-4, 1.0))

    for d in range(n_draws):
        w = int(winner_draws[d])
        log_leg[d, w] += float(coattail_alr[d])

    log_leg -= log_leg.max(axis=1, keepdims=True)
    coupled_leg_draws = np.exp(log_leg)
    coupled_leg_draws /= coupled_leg_draws.sum(axis=1, keepdims=True)

    coupled_leg = simulate_legislative_577(
        coupled_leg_draws,
        config=cfg,
        constituency_data=constituency_data,
        mrp_alr_offsets=mrp_alr_offsets,
        random_seed=random_seed + 1,
    )
    seat_draws = coupled_leg["seat_counts_draws"]  # (D, K)

    # Classify governance outcome per draw: aligned_majority | minority_government | cohabitation
    n_aligned = 0
    n_minority = 0
    n_cohab = 0

    for d in range(n_draws):
        pres_bloc = blocs[int(winner_draws[d])]
        aligned_blocs = ALIGNED_COALITION_MAP.get(pres_bloc, (pres_bloc,))
        aligned_idx = [blocs.index(b) for b in aligned_blocs]
        opp_idx = [i for i in range(n_blocs) if i not in aligned_idx]

        pres_own_seats = int(seat_draws[d, blocs.index(pres_bloc)])
        aligned_seats = int(seat_draws[d, aligned_idx].sum())
        max_opp_bloc_seats = int(seat_draws[d, opp_idx].max()) if opp_idx else 0
        opp_total_seats = int(seat_draws[d, opp_idx].sum()) if opp_idx else 0

        if pres_own_seats >= 289 or aligned_seats >= 289:
            n_aligned += 1
        elif (opp_total_seats >= 289 and max_opp_bloc_seats > pres_own_seats + 20) or (
            max_opp_bloc_seats >= 260 and max_opp_bloc_seats > aligned_seats + 30
        ):
            n_cohab += 1
        else:
            n_minority += 1

    cohabitation_probs = {
        "aligned_majority": round(n_aligned / n_draws, 4),
        "minority_government": round(n_minority / n_draws, 4),
        "cohabitation": round(n_cohab / n_draws, 4),
    }

    # Conditional seat forecasts grouped by Presidential winner
    conditional_by_winner: list[dict[str, Any]] = []
    for k, b_meta in enumerate(cfg.blocs):
        mask = winner_draws == k
        count = int(mask.sum())
        if count < max(5, int(0.01 * n_draws)):
            continue
        sub_seats = seat_draws[mask]
        aligned_idx = [blocs.index(b) for b in ALIGNED_COALITION_MAP.get(b_meta.id, (b_meta.id,))]
        aligned_sum = sub_seats[:, aligned_idx].sum(axis=1)
        opp_idx = [i for i in range(n_blocs) if i not in aligned_idx]
        opp_sum = sub_seats[:, opp_idx].sum(axis=1)

        cond_blocs = []
        for j, bj in enumerate(cfg.blocs):
            col = sub_seats[:, j]
            cond_blocs.append(
                {
                    "bloc": bj.id,
                    "short_name": bj.short_name,
                    "color": bj.color,
                    "median": int(np.round(np.median(col))),
                    "q05": int(np.quantile(col, 0.05)),
                    "q95": int(np.quantile(col, 0.95)),
                }
            )
        conditional_by_winner.append(
            {
                "president_bloc": b_meta.id,
                "president_name": b_meta.name,
                "color": b_meta.color,
                "win_prob": round(count / n_draws, 4),
                "prob_aligned_majority": round(float(np.mean(aligned_sum >= 289)), 4),
                "prob_cohabitation": round(float(np.mean((aligned_sum < 289) & (opp_sum >= 289))), 4),
                "seats": cond_blocs,
            }
        )

    conditional_by_winner.sort(key=lambda x: x["win_prob"], reverse=True)

    return {
        "coupled_legislative": coupled_leg,
        "cohabitation_probabilities": cohabitation_probs,
        "conditional_by_president": conditional_by_winner,
        "mean_coattail_alr": round(float(np.mean(coattail_alr)), 3),
    }
