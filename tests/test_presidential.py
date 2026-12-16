"""Tests for Presidential R1 & R2 simulation."""

import numpy as np
from model.bayesian.presidential import simulate_presidential
from model.config import load_config


def test_presidential_probabilities_sum_cleanly():
    cfg = load_config()
    rng = np.random.default_rng(42)
    alpha = np.array([1.5, 14.0, 17.0, 21.0, 9.0, 31.5, 3.5, 2.5])
    draws = rng.dirichlet(alpha * 2.0, size=300)

    out = simulate_presidential(draws, config=cfg)
    r1 = out["r1_summary"]

    sum_first = sum(x["prob_first"] for x in r1)
    sum_r2 = sum(x["prob_r2"] for x in r1)
    sum_win = sum(x["prob_win"] for x in r1)

    assert abs(sum_first - 1.0) < 1e-2
    assert abs(sum_r2 - 2.0) < 1e-2
    assert abs(sum_win - 1.0) < 1e-2
    assert len(out["r2_matchups"]) > 0
