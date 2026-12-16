"""Tests for candidate-level 2027 registry (incl. David Lisnard), EI calibration, and backtest scoring."""

import numpy as np
import pandas as pd

from model.backtest import compute_2022_backtest
from model.bayesian.candidates import load_candidates_registry, simulate_candidates
from model.bayesian.ei_calibration import calibrate_ei_from_communes
from model.config import load_config
from model.ingest.schema import resolve_candidate_bloc


def test_lisnard_and_full_2027_candidate_registry():
    cfg = load_config()
    reg = load_candidates_registry()
    ids = {c["id"] for c in reg["candidates"]}
    assert "lisnard" in ids
    assert "villepin" in ids
    assert "bellamy" in ids
    assert "knafo" in ids
    assert resolve_candidate_bloc("David Lisnard", cfg) == "LR"
    assert resolve_candidate_bloc("Bellamy", cfg) == "LR"

    rng = np.random.default_rng(77)
    alpha = np.array([1.5, 14.0, 17.0, 21.0, 9.0, 31.5, 3.5, 2.5])
    r1_draws = rng.dirichlet(alpha * 2.0, size=300)
    polls_df = pd.DataFrame(
        [
            {
                "election": "presidential_r1",
                "candidate_shares": '{"Lisnard": 0.035, "Philippe": 0.19, "Le Pen": 0.33}',
            }
        ]
    )
    res = simulate_candidates(r1_draws=r1_draws, polls_df=polls_df, config=cfg)
    cands = res["candidates"]
    lisnard = next(c for c in cands if c["id"] == "lisnard")
    assert lisnard["bloc"] == "LR"
    assert lisnard["n_polls_observed"] == 1
    assert lisnard["cond_r1_median"] > 0

    sum_r2 = sum(c["prob_r2"] for c in cands)
    sum_win = sum(c["prob_win"] for c in cands)
    assert abs(sum_r2 - 2.0) < 1e-2
    assert abs(sum_win - 1.0) < 1e-2


def test_backtest_and_ei_calibration_metrics():
    bt = compute_2022_backtest()
    assert 0.0 < bt["brier_top2"] < 0.25
    assert bt["log_loss_top2"] > 0.0
    assert 0.0 <= bt["coverage_90"] <= 1.0

    ei = calibrate_ei_from_communes()
    assert "ei" in ei
    assert "duel_anti_rn" in ei["ei"]
