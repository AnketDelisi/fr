"""Tests for v4 Gold-Standard Calibration & Spatial Overhaul."""

from __future__ import annotations

import numpy as np
import pandas as pd

from model.backtest import run_loeo_backtest
from model.bayesian.candidates import simulate_candidates_from_luce
from model.bayesian.legislative import simulate_legislative_577
from model.config import load_config
from model.ingest.datagouv import load_577_constituencies
from model.ingest.loader import apply_legal_blackout_cutoff
from model.ingest.schema import compute_effective_sample_size, validate_and_normalize_polls


def test_effectif_utile_imputation_and_preservation():
    cfg = load_config()
    assert compute_effective_sample_size("Ipsos", 1000) == 700
    assert compute_effective_sample_size("Ifop", 1000) == 680
    assert compute_effective_sample_size("UnknownHouse", 1000) == 670
    assert compute_effective_sample_size("Odoxa", 200) == 150

    df = pd.DataFrame(
        [
            {
                "election": "presidential_r1",
                "pollster": "Ipsos",
                "fieldwork_end": "2026-10-10",
                "sample_size": 1200,
                "RN": 0.32, "CEN": 0.20, "LFI": 0.16, "SOC_ECO": 0.14,
                "LR": 0.10, "REC": 0.04, "EXG": 0.02, "DIV": 0.02,
            },
            {
                "election": "presidential_r1",
                "pollster": "Ifop",
                "fieldwork_end": "2026-10-11",
                "sample_size": 1500,
                "effective_sample_size": 987,
                "RN": 0.31, "CEN": 0.21, "LFI": 0.16, "SOC_ECO": 0.14,
                "LR": 0.10, "REC": 0.04, "EXG": 0.02, "DIV": 0.02,
            },
        ]
    )
    norm = validate_and_normalize_polls(df, cfg)
    assert "effective_sample_size" in norm.columns
    ipsos_row = norm[norm["pollster"] == "Ipsos"].iloc[0]
    ifop_row = norm[norm["pollster"] == "Ifop"].iloc[0]
    assert int(ipsos_row["effective_sample_size"]) == 840
    assert int(ifop_row["effective_sample_size"]) == 987


def test_legal_blackout_cutoff_filters_post_friday_polls():
    # Election Sunday: 2027-04-11 -> Legal Friday cutoff: 2027-04-09 23:59 Europe/Paris
    dates = {"presidential_r1": "2027-04-11"}
    df = pd.DataFrame(
        [
            {"election": "presidential_r1", "fieldwork_end": "2027-04-09", "pollster": "Ifop"},
            {"election": "presidential_r1", "fieldwork_end": "2027-04-10", "pollster": "Ipsos"},
            {"election": "presidential_r1", "fieldwork_end": "2027-04-11", "pollster": "Elabe"},
            {"election": "presidential_r1", "fieldwork_end": "2026-12-01", "pollster": "Odoxa"},
        ]
    )
    filtered, n_drop = apply_legal_blackout_cutoff(df, election_dates=dates)
    assert n_drop == 2
    assert set(filtered["pollster"]) == {"Ifop", "Odoxa"}
    assert filtered.attrs["n_blackout_filtered"] == 2


def test_loeo_backtest_2007_2022_metrics():
    cfg = load_config()
    res = run_loeo_backtest(cfg)
    assert len(res["cycles"]) == 4
    assert [c["year"] for c in res["cycles"]] == [2007, 2012, 2017, 2022]

    agg = res["aggregate"]
    for key in ("mean_rmse_pp", "mean_mae_pp", "mean_brier_top2", "mean_brier_winner", "mean_log_loss", "mean_crps_pp", "mean_coverage_90"):
        assert np.isfinite(agg[key])
    assert 0.5 <= agg["mean_rmse_pp"] <= 5.0
    assert 0.5 <= agg["mean_coverage_90"] <= 1.0
    assert agg["r2_winner_hits"] == 4


def test_legislative_4_factor_spatial_and_incumbency():
    cfg = load_config()
    const_data = load_577_constituencies(fetch_online=False)
    assert const_data["total_constituencies"] == 577
    assert all("incumbent_2024_bloc" in c for c in const_data["constituencies"])

    n_draws = 120
    base = np.array([const_data["national_r1_shares"][b] for b in cfg.bloc_ids], dtype=float)
    draws = np.tile(base, (n_draws, 1))
    res = simulate_legislative_577(draws, config=cfg, constituency_data=const_data, random_seed=42)
    assert res["total_seats"] == 577
    assert res["spatial_model"] == "4_factor_region_urban_income_dept_incumbency"
    assert res["incumbency_bonus_alr_mean"] > 0.0
    assert res["seat_counts_draws"].shape == (n_draws, len(cfg.bloc_ids))
    assert np.all(res["seat_counts_draws"].sum(axis=1) == 577)


def test_simulator_exports_exact_u_draws_and_vote_utile():
    cfg = load_config()
    rng = np.random.default_rng(7)
    tracked = (
        "le_pen", "bardella", "melenchon", "glucksmann", "tondelier", "roussel",
        "philippe", "attal", "lisnard", "retailleau", "wauquiez", "zemmour", "knafo", "villepin",
    )
    u_draws = rng.normal(0.5, 0.3, size=(600, len(tracked)))
    sim = simulate_candidates_from_luce(
        u_elec_draws=u_draws,
        tracked_ids=tracked,
        r2_pair_summary={},
        polls_df=pd.DataFrame(),
        config=cfg,
        random_seed=99,
    )
    assert 0.1 < sim["vote_utile_mean"] < 0.4
    payload = sim["simulator"]
    assert payload["n_draws"] == 500
    assert len(payload["u_draws"]) == 500
    assert len(payload["u_draws"][0]) == len(payload["candidates"])
    assert "entry_probs" in payload
    assert "exclusive_groups" in payload
