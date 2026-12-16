"""Tests for Phase 3: endogenous turnout, correlated désistements, EI transfers, and joint coattails."""

import numpy as np
from model.bayesian.joint import simulate_joint_coattails
from model.bayesian.legislative import simulate_legislative_577
from model.bayesian.transfers import compute_legislative_r2_votes, load_ei_transfers
from model.config import load_config
from model.ingest.datagouv import load_577_constituencies


def test_ei_transfers_anti_rn_duel_vs_triangulaire():
    cfg = load_config()
    ei = load_ei_transfers()
    blocs = cfg.bloc_ids
    s1 = np.array([0.01, 0.14, 0.18, 0.21, 0.08, 0.34, 0.02, 0.02])

    qual_duel = np.zeros(len(blocs), dtype=bool)
    qual_duel[blocs.index("RN")] = True
    qual_duel[blocs.index("CEN")] = True

    votes_duel, winner_duel = compute_legislative_r2_votes(s1, qual_duel, blocs, cfg, ei)
    assert len(votes_duel) == 2
    # CEN should get strong anti-RN transfers from SOC_ECO, LFI, LR
    assert blocs[winner_duel] == "CEN"


def test_joint_coattails_and_cohabitation_probabilities():
    cfg = load_config()
    const_data = load_577_constituencies(fetch_online=False)
    rng = np.random.default_rng(101)

    n_draws = 80
    alpha = np.array([1.5, 12.5, 18.0, 19.5, 10.5, 32.0, 2.0, 4.0])
    leg_draws = rng.dirichlet(alpha * 2.5, size=n_draws)
    # Mix of CEN (idx 3) and RN (idx 5) Presidential winners
    pres_winners = rng.choice([cfg.bloc_ids.index("CEN"), cfg.bloc_ids.index("RN")], size=n_draws, p=[0.6, 0.4])

    res = simulate_joint_coattails(
        pres_winner_draws=pres_winners,
        leg_r1_draws=leg_draws,
        config=cfg,
        constituency_data=const_data,
    )
    cp = res["cohabitation_probabilities"]
    total_p = cp["aligned_majority"] + cp["minority_government"] + cp["cohabitation"]
    assert abs(total_p - 1.0) < 1e-3
    assert len(res["conditional_by_president"]) >= 2

    coupled = res["coupled_legislative"]
    assert coupled["total_seats"] == 577
    assert 0.30 <= coupled["round2_structure"]["mean_turnout_r1"] <= 0.80
    assert 0.0 <= coupled["round2_structure"]["mean_desistement_rate"] <= 1.0
    # National coalition pact induces genuine draw-to-draw variance in désistement rate
    assert np.std(coupled["desist_rates_draws"]) > 0.05
