"""Tests for Phase 2: fundamentals prior, reverse RW, LKJ covariance, scenario/mode bias, and joint R1+R2."""

import numpy as np
from model.bayesian.fundamentals import compute_fundamentals_prior
from model.bayesian.presidential import simulate_presidential
from model.bayesian.state_space import fit_state_space_model
from model.config import load_config
from model.ingest.loader import load_all_polls


def test_fundamentals_prior_valid_simplex():
    cfg = load_config()
    fund = compute_fundamentals_prior(election="presidential_r1", config=cfg)
    shares = fund["shares"]
    assert set(shares.keys()) == set(cfg.bloc_ids)
    assert abs(sum(shares.values()) - 1.0) < 1e-3
    assert fund["breakdown"]["two_term_fatigue_alr"] < 0


def test_v2_state_space_lkj_reverse_rw_and_joint_r2_converges():
    cfg = load_config()
    polls_df = load_all_polls(fetch_online=False, save_processed=False, config=cfg)
    r1_df = polls_df[polls_df["election"] == "presidential_r1"].tail(45).copy()
    r2_df = polls_df[polls_df["election"] == "presidential_r2"].tail(25).copy()

    fit = fit_state_space_model(
        r1_df,
        election_date=cfg.presidential_r1_date,
        election_type="presidential_r1",
        r2_polls_df=r2_df,
        config=cfg,
        draws=300,
        tune=350,
        chains=2,
        random_seed=2027,
    )
    diag = fit["diagnostics"]
    assert diag["max_rhat"] < 1.05, f"max_rhat too high: {diag}"
    assert diag["divergences"] <= 5
    assert fit["r2_posterior_params"] is not None
    assert len(fit["scenario_effects"]) >= 2
    assert len(fit["mode_effects"]) >= 1
    assert len(fit["cross_bloc_correlations"]) > 0

    pres_sim = simulate_presidential(
        fit["election_day_draws"],
        r2_posterior_params=fit["r2_posterior_params"],
        config=cfg,
    )
    assert pres_sim["transfer_summary"]["jointly_estimated"] is True
    assert pres_sim["winner_draws"].shape == (fit["election_day_draws"].shape[0],)
