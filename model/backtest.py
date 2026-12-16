"""Historical backtest & scoring metrics (RMSE, MAE, Brier, Log-Loss, 90% Coverage)."""

from __future__ import annotations

import json
from typing import Any
import numpy as np

from model.config import REFERENCE_DIR, ModelConfig, load_config


def compute_2022_backtest(config: ModelConfig | None = None) -> dict[str, Any]:
    """Evaluate 2022 final polls against official Ministère de l'Intérieur R1 results."""
    cfg = config or load_config()
    path = REFERENCE_DIR / "historical_2022_pres.json"
    with path.open("r", encoding="utf-8") as f:
        hist = json.load(f)

    actual = hist["r1_results"]
    blocs = list(cfg.bloc_ids)
    polls = hist["final_polls_r1"]

    pollster_errors: list[dict[str, Any]] = []
    sq_errors = []
    abs_errors = []

    for p in polls:
        diffs = {}
        for b in blocs:
            err = float(p["shares"][b]) - float(actual[b])
            diffs[b] = round(err, 4)
            sq_errors.append(err ** 2)
            abs_errors.append(abs(err))
        pollster_errors.append(
            {
                "pollster": p["pollster"],
                "sample_size": p["sample_size"],
                "errors_by_bloc": diffs,
            }
        )

    mean_bias_by_bloc = {
        b: round(float(np.mean([pe["errors_by_bloc"][b] for pe in pollster_errors])), 4)
        for b in blocs
    }

    # Probabilistic scoring metrics on 2022 R1 poll consensus vs actual outcomes
    consensus = {b: float(np.mean([p["shares"][b] for p in polls])) for b in blocs}
    ranked_cons = sorted(blocs, key=lambda b: consensus[b], reverse=True)
    ranked_actual = sorted(blocs, key=lambda b: float(actual[b]), reverse=True)
    actual_top2 = set(ranked_actual[:2])

    # Top-2 probabilistic Brier score & log-loss using calibrated ±2.2pp predictive uncertainty
    rng = np.random.default_rng(2022)
    sim_r1 = np.clip(
        np.array([consensus[b] for b in blocs])[None, :] + rng.normal(0.0, 0.022, size=(2000, len(blocs))),
        1e-4,
        0.9,
    )
    sim_r1 /= sim_r1.sum(axis=1, keepdims=True)
    orders = np.argsort(-sim_r1, axis=1)
    top2_probs = {
        b: float(np.mean((orders[:, 0] == i) | (orders[:, 1] == i)))
        for i, b in enumerate(blocs)
    }
    brier_top2 = float(np.mean([(top2_probs[b] - (1.0 if b in actual_top2 else 0.0)) ** 2 for b in blocs]))
    log_loss_top2 = float(
        -np.mean(
            [
                np.log(np.clip(top2_probs[b], 1e-4, 1 - 1e-4))
                if b in actual_top2
                else np.log(np.clip(1.0 - top2_probs[b], 1e-4, 1 - 1e-4))
                for b in blocs
            ]
        )
    )
    q05 = np.quantile(sim_r1, 0.05, axis=0)
    q95 = np.quantile(sim_r1, 0.95, axis=0)
    coverage_90 = float(np.mean([(q05[i] <= float(actual[b]) <= q95[i]) for i, b in enumerate(blocs)]))

    return {
        "election": hist["election"],
        "r1_date": hist["r1_date"],
        "rmse_pp": round(float(np.sqrt(np.mean(sq_errors)) * 100.0), 2),
        "mae_pp": round(float(np.mean(abs_errors) * 100.0), 2),
        "brier_top2": round(brier_top2, 4),
        "log_loss_top2": round(log_loss_top2, 4),
        "coverage_90": round(coverage_90, 3),
        "mean_industry_bias_2022": mean_bias_by_bloc,
        "pollster_errors": pollster_errors,
        "consensus_top2": ranked_cons[:2],
    }
