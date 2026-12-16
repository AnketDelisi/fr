"""Tests for v3 Luce / Masked-Softmax candidate PyMC model & Hierarchical R2 Pair model."""

import json
import numpy as np
import pandas as pd
from datetime import date, timedelta

from model.bayesian.candidate_state_space import fit_candidate_luce_model
from model.bayesian.candidates import simulate_candidates_from_luce
from model.bayesian.r2_model import fit_r2_pair_model
from model.config import load_config
from model.ingest.schema import validate_and_normalize_polls


def test_luce_masked_softmax_ignores_absent_candidates():
    cfg = load_config()
    rng = np.random.default_rng(2027)

    # True utilities: Le Pen (~32%), Lisnard (~16%), Philippe (~12%), Glucksmann (~13%), Melenchon (~18%)
    true_shares = {
        "Le Pen": 0.32,
        "Lisnard": 0.16,
        "Philippe": 0.12,
        "Glucksmann": 0.13,
        "Mélenchon": 0.18,
        "Zemmour": 0.04,
        "Tondelier": 0.03,
        "Arthaud": 0.02,
    }
    rows = []
    start = date(2026, 7, 1)
    for i in range(16):
        pollster = "Ifop" if i % 2 == 0 else "Elabe"
        c_map = dict(true_shares)
        # Half the polls omit Philippe completely; Luce must re-normalize without dragging Philippe down
        if i % 2 == 1:
            c_map.pop("Philippe")
        s = sum(c_map.values())
        c_norm = {k: round(v / s, 5) for k, v in c_map.items()}
        d_end = (start + timedelta(days=10 * i)).isoformat()
        rows.append(
            {
                "election": "presidential_r1",
                "pollster": pollster,
                "fieldwork_start": d_end,
                "fieldwork_end": d_end,
                "sample_size": 1400,
                "candidate_shares": json.dumps(c_norm),
                "EXG": c_norm.get("Arthaud", 0.0),
                "LFI": c_norm.get("Mélenchon", 0.0),
                "SOC_ECO": c_norm.get("Glucksmann", 0.0) + c_norm.get("Tondelier", 0.0),
                "CEN": c_norm.get("Philippe", 0.0),
                "LR": c_norm.get("Lisnard", 0.0),
                "RN": c_norm.get("Le Pen", 0.0),
                "REC": c_norm.get("Zemmour", 0.0),
                "DIV": 0.01,
            }
        )

    df = validate_and_normalize_polls(pd.DataFrame(rows), cfg)
    fit = fit_candidate_luce_model(df, election_date="2027-04-11", config=cfg, draws=150, tune=150, chains=2)
    assert fit["diagnostics"]["max_rhat"] < 1.08
    assert fit["diagnostics"]["divergences"] <= 3

    latest = fit["candidate_trajectory"][-1]["candidates"]
    # Philippe should remain near ~10-14%, NOT collapsed near 0% due to 50% omission
    assert latest["philippe"]["median"] > 0.07
    assert latest["lisnard"]["median"] > 0.10


def test_r2_pair_model_and_luce_simulator_payload():
    cfg = load_config()
    r2_df = pd.DataFrame(
        [
            {"candidate_a": "Le Pen", "candidate_b": "Philippe", "share_a": 0.51, "share_b": 0.49, "sample_size": 1500, "mid_date": "2026-11-01"},
            {"candidate_a": "Le Pen", "candidate_b": "Philippe", "share_a": 0.52, "share_b": 0.48, "sample_size": 1500, "mid_date": "2026-12-01"},
            {"candidate_a": "Le Pen", "candidate_b": "Mélenchon", "share_a": 0.61, "share_b": 0.39, "sample_size": 1500, "mid_date": "2026-12-05"},
        ]
    )
    r2_fit = fit_r2_pair_model(r2_df, config=cfg, draws=150, tune=150, chains=2)
    assert r2_fit["diagnostics"]["max_rhat"] < 1.05
    ps = r2_fit["pair_summary"]
    assert "le_pen__philippe" in ps
    assert 0.46 <= ps["le_pen__philippe"]["mean_share_c1"] <= 0.58
    assert ps["le_pen__melenchon"]["mean_share_c1"] > 0.55
