"""Tests for 577-seat Legislative simulation & French two-round rules."""

import numpy as np
from model.bayesian.legislative import simulate_legislative_577
from model.config import load_config
from model.ingest.datagouv import load_577_constituencies


def test_legislative_577_total_seats_and_rules():
    cfg = load_config()
    const_data = load_577_constituencies(fetch_online=False)
    assert const_data["total_constituencies"] == 577

    rng = np.random.default_rng(99)
    alpha = np.array([1.5, 12.5, 18.0, 19.5, 10.5, 32.0, 2.0, 4.0])
    draws = rng.dirichlet(alpha * 2.5, size=100)

    res = simulate_legislative_577(draws, config=cfg, constituency_data=const_data)
    assert res["total_seats"] == 577
    assert res["majority_threshold"] == 289
    assert len(res["departements"]) == 107

    # Sum of mean seats across all blocs must equal 577
    mean_sum = sum(s["mean"] for s in res["seat_summary"])
    assert abs(mean_sum - 577.0) < 0.5

    # Round 2 structure should sum to ~577 constituencies
    r2s = res["round2_structure"]
    struct_sum = (
        r2s["avg_r1_outright_wins"]
        + r2s["avg_duels"]
        + r2s["avg_triangulaires"]
        + r2s["avg_quadrangulaires"]
    )
    assert abs(struct_sum - 577.0) < 0.6
    assert r2s["avg_triangulaires"] >= 0.0
