"""Tests for Phase 4 Dynamic MRP demographic poststratification."""

import numpy as np
from model.bayesian.mrp import build_or_load_insee_demographics, compute_dynamic_mrp_offsets
from model.config import load_config


def test_insee_demographics_and_mrp_offsets():
    cfg = load_config()
    demog = build_or_load_insee_demographics()
    assert demog["total_constituencies"] == 577

    mrp = compute_dynamic_mrp_offsets(config=cfg)
    assert mrp["mrp_active"] is True
    assert mrp["alr_offsets"].shape == (577, len(cfg.bloc_ids))
    # Mean-centered across constituencies so national baseline is preserved
    assert np.allclose(mrp["alr_offsets"].mean(axis=0), 0.0, atol=1e-5)
