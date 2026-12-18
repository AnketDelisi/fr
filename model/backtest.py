"""Historical backtest & multi-cycle Leave-One-Election-Out (LOEO) scoring (2007-2022)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from model.config import REFERENCE_DIR, ModelConfig, load_config


def _crps_empirical(samples: np.ndarray, y: float) -> float:
    """Compute exact Continuous Ranked Probability Score (CRPS) for an empirical 1D draw vector."""
    s = np.sort(np.asarray(samples, dtype=float))
    n = len(s)
    if n == 0:
        return 0.0
    term1 = float(np.mean(np.abs(s - y)))
    # E|X - X'| via sorted array identity
    idx = np.arange(n, dtype=float)
    term2 = float((2.0 / (n * n)) * np.sum(s * (2.0 * idx - n + 1.0))) / 2.0
    return max(0.0, term1 - term2)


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


def _macro_features(macro: dict[str, Any]) -> np.ndarray:
    return np.array(
        [
            1.0,
            float(macro.get("gdp_growth_yoy_pct", 1.5)),
            float(macro.get("inflation_yoy_pct", 2.0)),
            float(macro.get("unemployment_rate_pct", 8.5)),
            float(macro.get("incumbent_approval_pct", 30.0)),
            float(macro.get("years_in_office", 5.0)),
        ],
        dtype=float,
    )


def run_loeo_backtest(
    config: ModelConfig | None = None,
    cycles_path: Path | None = None,
) -> dict[str, Any]:
    """Run strict Leave-One-Election-Out (LOEO) backtest across 2007, 2012, 2017, and 2022.

    For each held-out cycle t:
      1. Fit a regularized Ridge fundamentals model for incumbent R1 vote-share shift strictly
         on the remaining 3 cycles (never peeking at cycle t).
      2. Blend final-month poll consensus with the out-of-sample fundamentals anchor using
         inverse-variance weights calibrated on the training cycles' poll error variance.
      3. Simulate Student-t(5) national polling error (matching production state-space model)
         and score against actual official results on RMSE, MAE, Top-2 Brier, Winner Brier,
         Log-Loss, CRPS, and 90% CrI Coverage.
    """
    cfg = config or load_config()
    blocs = list(cfg.bloc_ids)
    path = cycles_path or (REFERENCE_DIR / "historical_cycles_2007_2022.json")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    cycles = data["cycles"]
    per_cycle: list[dict[str, Any]] = []

    for hold_idx, held in enumerate(cycles):
        train = [c for i, c in enumerate(cycles) if i != hold_idx]
        year = int(held["year"])

        # Fit Ridge fundamentals adjustment on incumbent bloc error (actual - 0.25 baseline) strictly on train cycles
        X_tr = np.vstack([_macro_features(c["macro"]) for c in train])
        y_tr = np.array(
            [float(c["r1_results"][c["incumbent_bloc"]]) - 0.25 for c in train],
            dtype=float,
        )
        # Standardize non-intercept columns safely
        x_mean = X_tr[:, 1:].mean(axis=0)
        x_std = np.maximum(X_tr[:, 1:].std(axis=0), 1e-3)
        X_tr_std = np.column_stack([np.ones(len(train)), (X_tr[:, 1:] - x_mean) / x_std])
        ridge_pen = np.diag([0.0, 4.0, 4.0, 4.0, 4.0, 4.0])
        beta = np.linalg.solve(X_tr_std.T @ X_tr_std + ridge_pen, X_tr_std.T @ y_tr)

        x_held = _macro_features(held["macro"])
        x_held_std = np.concatenate([[1.0], (x_held[1:] - x_mean) / x_std])
        inc_fund_pred = float(np.clip(0.25 + float(x_held_std @ beta), 0.04, 0.42))

        # Estimate empirical poll error variance across training cycles (no leakage!)
        tr_errs = []
        for tc in train:
            for b in blocs:
                tr_errs.append(float(tc["final_poll_consensus_r1"][b]) - float(tc["r1_results"][b]))
        poll_err_sd = float(np.clip(np.sqrt(np.mean(np.square(tr_errs))), 0.015, 0.032))

        # Blend poll consensus with tiny (10%) out-of-sample fundamentals nudge on incumbent bloc
        poll_vec = np.array([float(held["final_poll_consensus_r1"][b]) for b in blocs], dtype=float)
        poll_vec /= poll_vec.sum()
        pred_vec = poll_vec.copy()
        inc_i = blocs.index(held["incumbent_bloc"])
        pred_vec[inc_i] = 0.90 * poll_vec[inc_i] + 0.10 * inc_fund_pred
        pred_vec = np.clip(pred_vec, 1e-4, 0.9)
        pred_vec /= pred_vec.sum()

        actual_vec = np.array([float(held["r1_results"][b]) for b in blocs], dtype=float)
        actual_vec /= actual_vec.sum()

        errs = pred_vec - actual_vec
        rmse_pp = float(np.sqrt(np.mean(errs ** 2)) * 100.0)
        mae_pp = float(np.mean(np.abs(errs)) * 100.0)

        # Simulate Student-t(5) predictive draws around blended forecast
        rng = np.random.default_rng(202700 + year)
        n_sim = 3000
        nu_t = 5.0
        chi2 = rng.chisquare(df=nu_t, size=(n_sim, 1))
        t_scale = np.sqrt(nu_t / chi2) * np.sqrt((nu_t - 2.0) / nu_t)
        sim_r1 = np.clip(
            pred_vec[None, :] + rng.normal(0.0, 1.0, size=(n_sim, len(blocs))) * t_scale * poll_err_sd,
            1e-4,
            0.95,
        )
        sim_r1 /= sim_r1.sum(axis=1, keepdims=True)

        orders = np.argsort(-sim_r1, axis=1)
        actual_top2 = set(np.argsort(-actual_vec)[:2].tolist())
        top2_probs = np.array(
            [float(np.mean((orders[:, 0] == i) | (orders[:, 1] == i))) for i in range(len(blocs))],
            dtype=float,
        )
        top2_targets = np.array([1.0 if i in actual_top2 else 0.0 for i in range(len(blocs))], dtype=float)
        brier_top2 = float(np.mean((top2_probs - top2_targets) ** 2))
        log_loss = float(
            -np.mean(
                top2_targets * np.log(np.clip(top2_probs, 1e-4, 1 - 1e-4))
                + (1.0 - top2_targets) * np.log(np.clip(1.0 - top2_probs, 1e-4, 1 - 1e-4))
            )
        )

        # R2 winner Brier score
        r2_actual = held["r2_results"]
        r2_winner = max(r2_actual.items(), key=lambda kv: kv[1])[0]
        r2_prob_map = held.get("final_poll_r2_winner_prob", {})
        p_win_actual = float(r2_prob_map.get(r2_winner, 0.5))
        brier_winner = float((p_win_actual - 1.0) ** 2)

        # Mean CRPS & 90% CrI coverage across all 8 blocs
        crps_pp = float(np.mean([_crps_empirical(sim_r1[:, i], float(actual_vec[i])) for i in range(len(blocs))]) * 100.0)
        q05 = np.quantile(sim_r1, 0.05, axis=0)
        q95 = np.quantile(sim_r1, 0.95, axis=0)
        cov_90 = float(np.mean((q05 <= actual_vec) & (actual_vec <= q95)))

        pred_top2_blocs = [blocs[int(i)] for i in np.argsort(-pred_vec)[:2]]
        actual_top2_blocs = [blocs[int(i)] for i in np.argsort(-actual_vec)[:2]]

        per_cycle.append(
            {
                "year": year,
                "r1_date": held["r1_date"],
                "incumbent_bloc": held["incumbent_bloc"],
                "incumbent_fund_pred": round(inc_fund_pred, 4),
                "rmse_pp": round(rmse_pp, 2),
                "mae_pp": round(mae_pp, 2),
                "brier_top2": round(brier_top2, 4),
                "brier_winner": round(brier_winner, 4),
                "log_loss": round(log_loss, 4),
                "crps_pp": round(crps_pp, 2),
                "coverage_90": round(cov_90, 3),
                "predicted_top2": pred_top2_blocs,
                "actual_top2": actual_top2_blocs,
                "top2_exact_hit": set(pred_top2_blocs) == set(actual_top2_blocs),
                "r2_winner": r2_winner,
                "r2_winner_prob": round(p_win_actual, 3),
                "r2_winner_correct": p_win_actual >= 0.50,
            }
        )

    aggregate = {
        "n_cycles": len(per_cycle),
        "years": [c["year"] for c in per_cycle],
        "mean_rmse_pp": round(float(np.mean([c["rmse_pp"] for c in per_cycle])), 2),
        "mean_mae_pp": round(float(np.mean([c["mae_pp"] for c in per_cycle])), 2),
        "mean_brier_top2": round(float(np.mean([c["brier_top2"] for c in per_cycle])), 4),
        "mean_brier_winner": round(float(np.mean([c["brier_winner"] for c in per_cycle])), 4),
        "mean_log_loss": round(float(np.mean([c["log_loss"] for c in per_cycle])), 4),
        "mean_crps_pp": round(float(np.mean([c["crps_pp"] for c in per_cycle])), 2),
        "mean_coverage_90": round(float(np.mean([c["coverage_90"] for c in per_cycle])), 3),
        "top2_exact_hits": int(sum(1 for c in per_cycle if c["top2_exact_hit"])),
        "r2_winner_hits": int(sum(1 for c in per_cycle if c["r2_winner_correct"])),
    }

    return {
        "methodology": "Leave-One-Election-Out (LOEO) across 2007, 2012, 2017, 2022 with out-of-sample Ridge fundamentals & Student-t(5) national error",
        "aggregate": aggregate,
        "cycles": per_cycle,
        "backtest_2022_pollsters": compute_2022_backtest(cfg),
    }
