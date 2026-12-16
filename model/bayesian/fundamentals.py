"""Structural French macro fundamentals prior for Election Day anchoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import yaml

from model.config import REFERENCE_DIR, ModelConfig, load_config


def compute_fundamentals_prior(
    election: str = "presidential_r1",
    config: ModelConfig | None = None,
    fundamentals_path: Path | None = None,
) -> dict[str, Any]:
    """Compute structural Election Day prior in both simplex shares and ALR log-odds.

    Uses French macroeconomic indicators (inflation, unemployment, GDP growth),
    incumbent executive approval, and two-term fatigue penalty relative to
    historical baseline anchors.
    """
    cfg = config or load_config()
    path = fundamentals_path or (REFERENCE_DIR / "fundamentals_2027.yaml")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    blocs = list(cfg.bloc_ids)
    ref_bloc = cfg.reference_bloc
    ref_idx = blocs.index(ref_bloc)
    non_ref_blocs = [b for b in blocs if b != ref_bloc]

    base_map = raw["baseline_shares"][election]
    base_vec = np.array([float(base_map[b]) for b in blocs], dtype=float)
    base_vec /= base_vec.sum()

    macro = raw["macro_indicators"]
    sens = raw["sensitivities"]

    # Net incumbent performance index in ALR units
    approval_gap = float(macro["incumbent_approval_pct"]) - float(macro["incumbent_approval_neutral"])
    gdp_gap = float(macro["gdp_growth_yoy_pct"]) - float(macro["gdp_trend_pct"])
    infl_gap = float(macro["inflation_yoy_pct"]) - float(macro["inflation_target_pct"])
    unemp_gap = float(macro["unemployment_rate_pct"]) - float(macro["unemployment_neutral_pct"])
    fatigue = float(sens["two_term_fatigue_alr"]) if int(macro["incumbent_years_in_office"]) >= 8 else 0.0

    incumbent_shift = (
        float(sens["approval_slope"]) * approval_gap
        + float(sens["gdp_slope"]) * gdp_gap
        + float(sens["inflation_slope"]) * infl_gap
        + float(sens["unemployment_slope"]) * unemp_gap
        + fatigue
    )
    # Clamp structural shift so extreme macro inputs remain calibrated
    incumbent_shift = float(np.clip(incumbent_shift, -0.45, 0.45))

    # Convert baseline to ALR relative to DIV
    base_alr = np.log(np.array([base_vec[blocs.index(b)] / base_vec[ref_idx] for b in non_ref_blocs], dtype=float))

    # Apply incumbent shift to CEN and counter-shift to protest/opposition blocs
    adj_alr = base_alr.copy()
    inc_bloc = sens["incumbent_bloc"]
    if inc_bloc in non_ref_blocs:
        adj_alr[non_ref_blocs.index(inc_bloc)] += incumbent_shift

    anti_shift = -incumbent_shift
    for bloc_key, cap_key in (
        ("RN", "rn_protest_capture"),
        ("LFI", "lfi_protest_capture"),
        ("SOC_ECO", "soc_eco_capture"),
    ):
        if bloc_key in non_ref_blocs:
            adj_alr[non_ref_blocs.index(bloc_key)] += anti_shift * float(sens[cap_key]) * 0.45

    # Map back to simplex
    full = np.zeros(len(blocs), dtype=float)
    for k, b in enumerate(non_ref_blocs):
        full[blocs.index(b)] = adj_alr[k]
    full -= full.max()
    shares = np.exp(full)
    shares /= shares.sum()

    # Exact ALR of the normalized shares
    alr_mean = np.log(np.array([shares[blocs.index(b)] / shares[ref_idx] for b in non_ref_blocs], dtype=float))
    prior_sd_scalar = float(raw["prior_alr_sd"][election])
    alr_sd = np.full(len(non_ref_blocs), prior_sd_scalar, dtype=float)

    return {
        "election": election,
        "alr_mean": alr_mean,
        "alr_sd": alr_sd,
        "shares": {b: round(float(shares[i]), 4) for i, b in enumerate(blocs)},
        "breakdown": {
            "approval_gap_pp": round(approval_gap, 2),
            "gdp_gap_pp": round(gdp_gap, 2),
            "inflation_gap_pp": round(infl_gap, 2),
            "unemployment_gap_pp": round(unemp_gap, 2),
            "two_term_fatigue_alr": round(fatigue, 3),
            "net_incumbent_alr_shift": round(incumbent_shift, 3),
        },
    }
