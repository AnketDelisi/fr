"""Direct Hierarchical Candidate-Pair Round 2 Model.

Fits a hierarchical Bayesian model directly on all live Wikipedia Round 2 head-to-head
matchup polls (`candidate_a vs candidate_b`), shrunk toward a structural ideological +
commune-calibrated Ecological Inference prior for unpolled pairs.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_root = Path(__file__).resolve().parent.parent.parent
_pt_cache = ".pytensor_cache"
(_root / _pt_cache).mkdir(parents=True, exist_ok=True)
if shutil.which("g++") is None:
    os.environ.setdefault("PYTENSOR_FLAGS", f"cxx=,base_compiledir={_pt_cache}")
else:
    os.environ.setdefault("PYTENSOR_FLAGS", f"base_compiledir={_pt_cache}")

import pymc as pm  # noqa: E402

from model.bayesian.candidates import load_candidates_registry  # noqa: E402
from model.bayesian.diagnostics import compute_mcmc_diagnostics  # noqa: E402
from model.bayesian.transfers import load_ei_transfers  # noqa: E402
from model.config import ModelConfig, load_config  # noqa: E402

logger = logging.getLogger(__name__)


def _structural_r2_prior_logit(
    cand_a: dict[str, Any],
    cand_b: dict[str, Any],
    all_cands: list[dict[str, Any]],
    ei_cfg: dict[str, Any],
    config: ModelConfig,
) -> float:
    """Compute structural prior log-odds for candidate A beating candidate B in Round 2."""
    # Evaluate over baseline shares + commune-calibrated EI anti-RN transfers
    ideol_a = float(cand_a["ideology"])
    ideol_b = float(cand_b["ideology"])
    far_right = {"RN", "REC"}
    a_fr = cand_a["bloc"] in far_right
    b_fr = cand_b["bloc"] in far_right

    anti_rn_cfg = ei_cfg.get("duel_anti_rn", {})
    abst_map = anti_rn_cfg.get("abstention_rate_non_finalist", {})
    anti_map = anti_rn_cfg.get("anti_rn_share_among_voters", {})

    # Approximate national R1 bloc weights for structural prior
    bloc_w = {"EXG": 0.015, "LFI": 0.145, "SOC_ECO": 0.165, "CEN": 0.15, "LR": 0.15, "RN": 0.32, "REC": 0.035, "DIV": 0.02}

    v_a = 0.0
    v_b = 0.0
    for b_id, w in bloc_w.items():
        if b_id == cand_a["bloc"]:
            v_a += w * 0.94
            continue
        if b_id == cand_b["bloc"]:
            v_b += w * 0.94
            continue

        if a_fr and not b_fr:
            abst = float(abst_map.get(b_id, 0.28))
            p_anti = float(anti_map.get(b_id, 0.65))
            act = w * (1.0 - abst)
            v_b += act * p_anti
            v_a += act * (1.0 - p_anti)
        elif b_fr and not a_fr:
            abst = float(abst_map.get(b_id, 0.28))
            p_anti = float(anti_map.get(b_id, 0.65))
            act = w * (1.0 - abst)
            v_a += act * p_anti
            v_b += act * (1.0 - p_anti)
        else:
            pos_k = float(config.ideological_positions.get(b_id, 0.5))
            da = abs(pos_k - ideol_a)
            db = abs(pos_k - ideol_b)
            pa = 1.0 / (1.0 + np.exp((da - db) / 0.22))
            act = w * 0.75
            v_a += act * pa
            v_b += act * (1.0 - pa)

    share_a = float(np.clip(v_a / max(v_a + v_b, 1e-6), 0.20, 0.80))
    return float(np.log(share_a / (1.0 - share_a)))


def fit_r2_pair_model(
    r2_polls_df: pd.DataFrame,
    config: ModelConfig | None = None,
    draws: int = 400,
    tune: int = 400,
    chains: int = 2,
    random_seed: int = 202708,
) -> dict[str, Any]:
    """Fit hierarchical Bayesian R2 candidate-pair model on live R2 matchup polls."""
    cfg = config or load_config()
    reg = load_candidates_registry()
    all_cands: list[dict[str, Any]] = reg["candidates"]
    cand_by_id = {c["id"]: c for c in all_cands}
    ei_cfg = load_ei_transfers()

    lookup: dict[str, str] = {}
    for c in all_cands:
        lookup[c["name"].lower()] = c["id"]
        for al in c.get("aliases", []):
            lookup[str(al).lower()] = c["id"]

    def _resolve_cid(name: str) -> str | None:
        low = str(name or "").strip().lower()
        if low in lookup:
            return lookup[low]
        for al, cid in lookup.items():
            if len(al) >= 4 and al in low:
                return cid
        return None

    # Aggregate valid R2 poll observations by canonical ordered pair (cid1 < cid2)
    pair_obs: list[dict[str, Any]] = []
    if not r2_polls_df.empty:
        for _, row in r2_polls_df.iterrows():
            ca = _resolve_cid(str(row.get("candidate_a", "")))
            cb = _resolve_cid(str(row.get("candidate_b", "")))
            sa = float(row.get("share_a", 0.0))
            sb = float(row.get("share_b", 0.0))
            if not ca or not cb or ca == cb or (sa + sb) <= 0.0:
                continue
            sa_norm = sa / (sa + sb)
            if ca < cb:
                c1, c2, y1 = ca, cb, sa_norm
            else:
                c1, c2, y1 = cb, ca, 1.0 - sa_norm
            eff_n = float(row.get("effective_sample_size", row.get("sample_size", 1000)) or 1000)
            pair_obs.append(
                {
                    "pair": (c1, c2),
                    "y1": float(np.clip(y1, 0.15, 0.85)),
                    "sample_size": max(150.0, eff_n),
                    "mid_date": str(row.get("mid_date", "2026-06-01")),
                }
            )

    if not pair_obs:
        # Pure structural EI prior fallback when no R2 polls exist
        pair_summary: dict[str, dict[str, Any]] = {}
        for i, c1 in enumerate(all_cands):
            for c2 in all_cands[i + 1 :]:
                ca_id, cb_id = (c1["id"], c2["id"]) if c1["id"] < c2["id"] else (c2["id"], c1["id"])
                logit_prior = _structural_r2_prior_logit(cand_by_id[ca_id], cand_by_id[cb_id], all_cands, ei_cfg, cfg)
                sh_mean = float(1.0 / (1.0 + np.exp(-logit_prior)))
                pair_summary[f"{ca_id}__{cb_id}"] = {
                    "c1": ca_id,
                    "c2": cb_id,
                    "n_polls": 0,
                    "mean_share_c1": round(sh_mean, 4),
                    "sd_share_c1": 0.055,
                }
        return {"pair_summary": pair_summary, "n_r2_polls": 0, "diagnostics": {"status": "pass", "max_rhat": 1.0, "min_ess_bulk": 1000.0, "divergences": 0}}

    obs_df = pd.DataFrame(pair_obs)
    # Recency-weight observation SD slightly (older 2024 R2 polls carry wider uncertainty)
    dts = pd.to_datetime(obs_df["mid_date"], errors="coerce")
    max_dt = dts.max()
    days_ago = np.maximum(0.0, (max_dt - dts).dt.days.fillna(180).to_numpy(dtype=float))
    recency_inflation = 1.0 + 0.35 * (days_ago / 180.0)

    unique_pairs = sorted(obs_df["pair"].unique().tolist())
    pair_idx = np.array([unique_pairs.index(p) for p in obs_df["pair"]], dtype=int)
    y_obs = obs_df["y1"].to_numpy(dtype=float)
    obs_sd = np.sqrt(y_obs * (1.0 - y_obs) / obs_df["sample_size"].to_numpy(dtype=float) + 0.015**2) * recency_inflation

    prior_logits = np.array(
        [_structural_r2_prior_logit(cand_by_id[c1], cand_by_id[c2], all_cands, ei_cfg, cfg) for c1, c2 in unique_pairs],
        dtype=float,
    )

    with pm.Model() as model:
        sigma_pair = pm.Gamma("sigma_pair", alpha=2.5, beta=12.0)  # mean ~0.21 logit
        pair_logit = pm.Normal("pair_logit", mu=prior_logits, sigma=sigma_pair, shape=(len(unique_pairs),))
        p_c1 = pm.math.sigmoid(pair_logit)
        pm.StudentT("y_r2_obs", nu=7.0, mu=p_c1[pair_idx], sigma=obs_sd, observed=y_obs)

        try:
            idata = pm.sample(
                draws=draws,
                tune=tune,
                chains=chains,
                cores=1,
                nuts_sampler="nutpie",
                target_accept=0.90,
                progressbar=False,
                random_seed=random_seed,
            )
        except Exception:
            idata = pm.sample(
                draws=draws,
                tune=tune,
                chains=chains,
                cores=1,
                target_accept=0.90,
                progressbar=False,
                random_seed=random_seed,
            )

    diagnostics = compute_mcmc_diagnostics(idata)
    pair_logit_post = np.asarray(idata.posterior["pair_logit"]).reshape(-1, len(unique_pairs))
    p_post = 1.0 / (1.0 + np.exp(-pair_logit_post))  # (D, n_pairs)

    pair_summary = {}
    observed_set = set(unique_pairs)
    for p_i, (c1, c2) in enumerate(unique_pairs):
        col = p_post[:, p_i]
        # Combine posterior estimation SD with realistic 4-month-out national R2 campaign swing SD (~0.032)
        total_sd = float(np.sqrt(np.var(col) + 0.032**2))
        pair_summary[f"{c1}__{c2}"] = {
            "c1": c1,
            "c2": c2,
            "n_polls": int((obs_df["pair"] == (c1, c2)).sum()),
            "mean_share_c1": round(float(np.mean(col)), 4),
            "sd_share_c1": round(total_sd, 4),
        }

    # Populate all remaining unpolled pairs from structural EI prior + wider uncertainty
    for i, c1_meta in enumerate(all_cands):
        for c2_meta in all_cands[i + 1 :]:
            ca, cb = (c1_meta["id"], c2_meta["id"]) if c1_meta["id"] < c2_meta["id"] else (c2_meta["id"], c1_meta["id"])
            if (ca, cb) in observed_set:
                continue
            lp = _structural_r2_prior_logit(cand_by_id[ca], cand_by_id[cb], all_cands, ei_cfg, cfg)
            sh = float(1.0 / (1.0 + np.exp(-lp)))
            pair_summary[f"{ca}__{cb}"] = {
                "c1": ca,
                "c2": cb,
                "n_polls": 0,
                "mean_share_c1": round(sh, 4),
                "sd_share_c1": 0.052,
            }

    return {
        "pair_summary": pair_summary,
        "n_r2_polls": len(obs_df),
        "diagnostics": diagnostics,
    }
