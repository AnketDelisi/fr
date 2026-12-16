"""Smoke test for PyMC Bayesian state-space model & house-effect recovery."""

import numpy as np
import pandas as pd
from datetime import date, timedelta

from model.bayesian.state_space import fit_state_space_model
from model.config import load_config
from model.ingest.schema import validate_and_normalize_polls


def test_state_space_recovers_injected_house_bias():
    cfg = load_config()
    blocs = list(cfg.bloc_ids)
    rng = np.random.default_rng(123)

    # Synthetic true shares + injected opposing house biases for PollsterA (+RN) vs PollsterB (-RN)
    base = np.array([0.015, 0.14, 0.17, 0.21, 0.09, 0.31, 0.04, 0.025])
    rn_idx = blocs.index("RN")
    cen_idx = blocs.index("CEN")

    rows = []
    start = date(2026, 6, 1)
    for i in range(16):
        pollster = "Ifop" if i % 2 == 0 else "Ipsos"
        bias = np.zeros(len(blocs))
        if pollster == "Ifop":
            bias[rn_idx] += 0.035
            bias[cen_idx] -= 0.035
        else:
            bias[rn_idx] -= 0.035
            bias[cen_idx] += 0.035
        shares = np.clip(base + bias + rng.normal(0.0, 0.004, size=len(blocs)), 0.005, 0.8)
        shares /= shares.sum()
        d_end = (start + timedelta(days=7 * i)).isoformat()
        rec = {
            "election": "presidential_r1",
            "pollster": pollster,
            "fieldwork_start": d_end,
            "fieldwork_end": d_end,
            "sample_size": 1500,
            "source": "test",
        }
        for k, b in enumerate(blocs):
            rec[b] = float(shares[k])
        rows.append(rec)

    df = validate_and_normalize_polls(pd.DataFrame(rows), cfg)
    res = fit_state_space_model(
        df,
        election_date="2027-04-11",
        draws=100,
        tune=100,
        chains=2,
        config=cfg,
        random_seed=77,
    )
    assert res["diagnostics"]["max_rhat"] < 1.15
    assert res["election_day_draws"].shape == (200, len(blocs))
    assert np.allclose(res["election_day_draws"].sum(axis=1), 1.0, atol=1e-4)

    he_by_pollster = {h["pollster"]: h["effects"] for h in res["house_effects"]}
    assert he_by_pollster["Ifop"]["RN"]["mean_pp"] > he_by_pollster["Ipsos"]["RN"]["mean_pp"]
