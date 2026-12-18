"""Direct Candidate-Level PyMC State-Space Model with Luce / Masked-Softmax Choice Likelihood.

Models the top 14 actively polled 2027 candidates + 'other' (reference utility = 0)
directly on a 21-day latent utility grid:
- Luce / Masked-Softmax: in each poll i, softmax is computed ONLY over candidates
  actually fielded in poll i, preventing absent candidates from distorting baselines.
- Non-centered random walk with zero-avoiding Gamma(3.0, 120.0) innovation scale.
- Pollster bloc-level ZeroSumNormal house effects + pollster overdispersion tau.
- Light Election Day fundamentals anchor (polls dominate within 6 months).
"""

from __future__ import annotations

import json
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

_nb_cache = str(_root / ".numba_cache")
os.makedirs(_nb_cache, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", _nb_cache)

import pymc as pm  # noqa: E402
import pytensor.tensor as pt  # noqa: E402

from model.bayesian.candidates import load_candidates_registry  # noqa: E402
from model.bayesian.diagnostics import compute_mcmc_diagnostics  # noqa: E402
from model.bayesian.fundamentals import compute_fundamentals_prior  # noqa: E402
from model.bayesian.state_space import _date_interpolation_indices, _load_historical_house_priors  # noqa: E402
from model.config import ModelConfig, load_config  # noqa: E402

logger = logging.getLogger(__name__)

# Top 14 directly modeled 2027 Presidential candidates (plus 'other' reference = 0)
TRACKED_CANDIDATE_IDS: tuple[str, ...] = (
    "le_pen",
    "bardella",
    "melenchon",
    "glucksmann",
    "tondelier",
    "roussel",
    "philippe",
    "attal",
    "lisnard",
    "retailleau",
    "wauquiez",
    "zemmour",
    "knafo",
    "villepin",
)

# Consensus baseline ballot used to render directly comparable 0-45% candidate trendlines
CONSENSUS_BALLOT_BASE: tuple[str, ...] = (
    "le_pen",
    "melenchon",
    "glucksmann",
    "tondelier",
    "roussel",
    "philippe",
    "lisnard",
    "retailleau",
    "zemmour",
    "villepin",
)

# Mutual swap rules when computing a candidate's conditional trendline if not on base ballot
CONDITIONAL_SWAPS: dict[str, str] = {
    "bardella": "le_pen",
    "attal": "philippe",
    "wauquiez": "retailleau",
    "knafo": "zemmour",
}


def _build_candidate_lookup(candidates: list[dict[str, Any]]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for c in candidates:
        lookup[c["name"].lower()] = c["id"]
        for al in c.get("aliases", []):
            lookup[str(al).lower()] = c["id"]
    return lookup


def _parse_poll_candidate_matrix(
    df: pd.DataFrame,
    tracked_ids: tuple[str, ...],
    candidates: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert `candidate_shares` JSON column into (Y_mat, fielded_mask, valid_rows)."""
    lookup = _build_candidate_lookup(candidates)
    n_polls = len(df)
    n_choices = len(tracked_ids) + 1  # last column is 'other'
    id_to_col = {cid: i for i, cid in enumerate(tracked_ids)}
    other_col = len(tracked_ids)

    Y = np.zeros((n_polls, n_choices), dtype=float)
    mask = np.zeros((n_polls, n_choices), dtype=bool)
    valid_row = np.zeros(n_polls, dtype=bool)

    for row_i, (_, row) in enumerate(df.iterrows()):
        raw_json = str(row.get("candidate_shares", "{}") or "{}")
        try:
            c_map = json.loads(raw_json)
        except Exception:
            c_map = {}
        if not isinstance(c_map, dict) or not c_map:
            continue

        row_vals = np.zeros(n_choices, dtype=float)
        row_mask = np.zeros(n_choices, dtype=bool)
        for k_name, v_share in c_map.items():
            val = float(v_share)
            if val <= 0:
                continue
            low_k = str(k_name).strip().lower()
            cid = lookup.get(low_k)
            if cid is None:
                for al_k, c_id in lookup.items():
                    if len(al_k) >= 4 and al_k in low_k:
                        cid = c_id
                        break
            if cid is not None and cid in id_to_col:
                col_idx = id_to_col[cid]
                row_vals[col_idx] += val
                row_mask[col_idx] = True
            else:
                row_vals[other_col] += val
                row_mask[other_col] = True

        # Ensure 'other' column always has positive support for reference stability
        row_mask[other_col] = True
        if row_vals[other_col] <= 0:
            row_vals[other_col] = 0.015

        tot = row_vals.sum()
        if tot <= 0.4 or row_mask.sum() < 5:
            continue
        row_vals /= tot
        row_vals = np.where(row_mask, np.maximum(row_vals, 1e-4), 0.0)
        row_vals /= row_vals.sum()

        Y[row_i] = row_vals
        mask[row_i] = row_mask
        valid_row[row_i] = True

    return Y, mask, valid_row


def fit_candidate_luce_model(
    polls_df: pd.DataFrame,
    election_date: str,
    config: ModelConfig | None = None,
    draws: int = 350,
    tune: int = 350,
    chains: int = 2,
    random_seed: int = 202703,
) -> dict[str, Any]:
    """Fit direct 14-candidate + 'other' PyMC state-space model using Masked-Softmax (Luce)."""
    cfg = config or load_config()
    reg = load_candidates_registry()
    all_cands: list[dict[str, Any]] = reg["candidates"]
    cand_by_id = {c["id"]: c for c in all_cands}

    tracked_ids = TRACKED_CANDIDATE_IDS
    n_tracked = len(tracked_ids)
    n_choices = n_tracked + 1

    r1_df = polls_df[polls_df["election"] == "presidential_r1"].sort_values("mid_date").reset_index(drop=True)
    Y_raw, mask_raw, valid_rows = _parse_poll_candidate_matrix(r1_df, tracked_ids, all_cands)

    df = r1_df[valid_rows].reset_index(drop=True)
    Y = Y_raw[valid_rows]
    fielded_mask = mask_raw[valid_rows]

    if len(df) < 4:
        raise ValueError(f"Insufficient candidate-level R1 polls ({len(df)}) for Luce model.")

    mid_dates = pd.to_datetime(df["mid_date"])
    min_dt = mid_dates.min()
    max_poll_dt = mid_dates.max()
    elec_dt = pd.to_datetime(election_date)
    end_dt = max(max_poll_dt, elec_dt)

    # 21-day knot grid ending at Election Day
    total_days = max(21, int((end_dt - min_dt).days))
    n_knots = max(3, int(np.ceil(total_days / 21.0)) + 1)
    knot_dates = pd.date_range(start=min_dt, end=end_dt, periods=n_knots)

    left_idx, right_idx, w_right = _date_interpolation_indices(df["mid_date"], knot_dates)
    w_left = 1.0 - w_right

    pollsters = sorted(df["pollster"].unique().tolist())
    n_pollsters = len(pollsters)
    pollster_idx = np.array([pollsters.index(p) for p in df["pollster"]], dtype=int)
    # Weight likelihood strictly by effectif utile (fallback to sample_size if absent)
    eff_col = "effective_sample_size" if "effective_sample_size" in df.columns else "sample_size"
    sample_sizes = np.maximum(150.0, pd.to_numeric(df[eff_col], errors="coerce").fillna(df["sample_size"]).to_numpy(dtype=float))

    # Map each tracked candidate to its parent bloc (for ZeroSumNormal bloc-level house effects)
    blocs = list(cfg.bloc_ids)
    ref_bloc = cfg.reference_bloc
    non_ref_blocs = [b for b in blocs if b != ref_bloc]
    n_alr_blocs = len(non_ref_blocs)
    cand_bloc_alr_idx = [
        non_ref_blocs.index(cand_by_id[cid]["bloc"]) if cand_by_id[cid]["bloc"] in non_ref_blocs else -1
        for cid in tracked_ids
    ]
    he_prior_centered = _load_historical_house_priors(pollsters, non_ref_blocs)

    # Initial utility priors from fundamentals + within-bloc prior shares
    fund = compute_fundamentals_prior("presidential_r1", config=cfg)
    other_share = max(fund["shares"].get("EXG", 0.015) + fund["shares"].get("DIV", 0.02), 0.025)
    init_u_prior = np.zeros(n_tracked, dtype=float)
    for k, cid in enumerate(tracked_ids):
        c_meta = cand_by_id[cid]
        b_share = fund["shares"].get(c_meta["bloc"], 0.05)
        est_share = max(b_share * float(c_meta["within_bloc_prior_share"]), 0.012)
        init_u_prior[k] = float(np.log(est_share / other_share))

    # Build sparse mapping matrix C_bloc of shape (n_alr_blocs, n_choices) to broadcast bloc house effects
    he_proj = np.zeros((n_alr_blocs, n_choices), dtype=float)
    for k, b_idx in enumerate(cand_bloc_alr_idx):
        if b_idx >= 0:
            he_proj[b_idx, k] = 1.0

    # Build sparse mapping matrix for shared bloc factors (ONLY multi-candidate blocs to avoid additive ridge!)
    multi_bloc_rows = [r for r in range(n_alr_blocs) if he_proj[r, :n_tracked].sum() >= 2.0]
    he_proj_multi = he_proj[multi_bloc_rows, :n_tracked]  # (n_multi_blocs, n_tracked)
    n_multi_blocs = len(multi_bloc_rows)

    with pm.Model() as model:
        init_u = pm.Normal("init_u", mu=init_u_prior, sigma=0.75, shape=(n_tracked,))
        # Correlated candidate-level factor random walk:
        # Shared multi-candidate bloc innovations (RN, SOC_ECO, CEN, LR, REC) + tighter candidate-specific innovations
        sigma_cand_rw = pm.Gamma("sigma_cand_rw", alpha=3.0, beta=200.0, shape=(n_tracked,))
        z_cand = pm.Normal("z_cand", mu=0.0, sigma=1.0, shape=(n_knots - 1, n_tracked))
        cand_innov = z_cand * sigma_cand_rw[None, :]
        if n_multi_blocs >= 1:
            sigma_bloc_rw = pm.Gamma("sigma_bloc_rw", alpha=3.0, beta=130.0, shape=(n_multi_blocs,))
            z_bloc = pm.Normal("z_bloc", mu=0.0, sigma=1.0, shape=(n_knots - 1, n_multi_blocs))
            shared_innov = pt.dot(
                z_bloc * sigma_bloc_rw[None, :],
                pt.as_tensor_variable(he_proj_multi),
            )
            innovations = shared_innov + cand_innov
        else:
            innovations = cand_innov
        u_knots = pm.Deterministic(
            "u_knots",
            pt.concatenate([init_u[None, :], init_u[None, :] + pt.cumsum(innovations, axis=0)], axis=0),
        )
        u_elec = pm.Deterministic("u_elec", u_knots[-1])

        # Gentle structural Election Day anchor (allows polls to dominate within ~4-6 months)
        pm.Normal("fund_anchor", mu=u_elec, sigma=0.65, observed=init_u_prior)

        # Bloc-level pollster house effects mapped cleanly onto candidate utilities
        if n_pollsters >= 2:
            he_raw = pm.ZeroSumNormal("house_effect_raw", sigma=0.10, shape=(n_alr_blocs, n_pollsters))
            house_effect_bloc = pm.Deterministic("house_effect", 0.30 * he_prior_centered + he_raw.T)
        else:
            house_effect_bloc = pt.zeros((1, n_alr_blocs))

        he_cand = pt.dot(house_effect_bloc, pt.as_tensor_variable(he_proj))  # (n_pollsters, n_choices)
        tau_pollster = pm.HalfNormal("tau_pollster", sigma=0.012, shape=(n_pollsters,))

        u_poll_latent = u_knots[left_idx] * w_left[:, None] + u_knots[right_idx] * w_right[:, None]
        u_poll_full = pt.concatenate([u_poll_latent, pt.zeros((len(df), 1))], axis=1)
        logits_poll = u_poll_full + he_cand[pollster_idx]

        # Luce Masked-Softmax: absent candidates are excluded (-1e6) from the denominator
        mask_pt = pt.as_tensor_variable(fielded_mask)
        masked_logits = pt.switch(mask_pt, logits_poll, -1e6)
        theta_poll = pm.math.softmax(masked_logits, axis=-1)

        sampling_var = theta_poll * (1.0 - theta_poll) / sample_sizes[:, None]
        raw_sigma = pt.sqrt(sampling_var + (tau_pollster[pollster_idx, None] ** 2) + 1e-6)
        obs_sigma = pt.switch(mask_pt, raw_sigma, 3.0)

        pm.StudentT("y_obs", nu=7.0, mu=theta_poll, sigma=obs_sigma, observed=Y)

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
        except Exception as exc:
            logger.warning("nutpie failed (%s); falling back to PyMC NUTS.", exc)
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

    u_knots_post = np.asarray(idata.posterior["u_knots"]).reshape(-1, n_knots, n_tracked)
    u_elec_post = np.asarray(idata.posterior["u_elec"]).reshape(-1, n_tracked)
    tau_post = np.asarray(idata.posterior["tau_pollster"]).reshape(-1, n_pollsters)
    n_total_draws = u_knots_post.shape[0]
    if n_pollsters >= 2:
        he_post = np.asarray(idata.posterior["house_effect"]).reshape(-1, n_pollsters, n_alr_blocs)
    else:
        he_post = np.zeros((n_total_draws, 1, n_alr_blocs), dtype=float)

    # Compute comparable 0-45% conditional candidate trajectories on consensus ballot
    last_poll_knot = int(np.clip(np.searchsorted(knot_dates, max_poll_dt, side="right"), 1, n_knots))
    id_to_idx = {cid: i for i, cid in enumerate(tracked_ids)}

    def _eval_ballot_traj(ballot_ids: list[str], target_cid: str) -> np.ndarray:
        """Return (N_draws, n_knots) share of target_cid on specified ballot (+ 'other')."""
        b_indices = [id_to_idx[cid] for cid in ballot_ids if cid in id_to_idx]
        t_pos = b_indices.index(id_to_idx[target_cid])
        sub_u = u_knots_post[:, :, b_indices]  # (D, T, M)
        full_u = np.concatenate([sub_u, np.zeros((n_total_draws, n_knots, 1))], axis=2)
        full_u -= full_u.max(axis=2, keepdims=True)
        e_u = np.exp(full_u)
        probs = e_u / e_u.sum(axis=2, keepdims=True)
        return probs[:, :, t_pos]

    cand_shares_traj: dict[str, np.ndarray] = {}
    for cid in tracked_ids:
        ballot = list(CONSENSUS_BALLOT_BASE)
        if cid not in ballot:
            swap_out = CONDITIONAL_SWAPS.get(cid)
            if swap_out and swap_out in ballot:
                ballot[ballot.index(swap_out)] = cid
            else:
                ballot.append(cid)
        cand_shares_traj[cid] = _eval_ballot_traj(ballot, cid)

    trajectory: list[dict[str, Any]] = []
    for k_i, k_dt in enumerate(knot_dates):
        rec: dict[str, Any] = {
            "date": k_dt.strftime("%Y-%m-%d"),
            "is_forecast": bool(k_dt > max_poll_dt),
            "candidates": {},
        }
        for cid in tracked_ids:
            vals = cand_shares_traj[cid][:, k_i]
            rec["candidates"][cid] = {
                "median": round(float(np.median(vals)), 4),
                "q05": round(float(np.quantile(vals, 0.05)), 4),
                "q95": round(float(np.quantile(vals, 0.95)), 4),
            }
        trajectory.append(rec)

    # Raw candidate poll dots for CandidatePollingChart
    candidate_poll_dots: list[dict[str, Any]] = []
    for r_i, row in df.iterrows():
        dots: dict[str, float] = {}
        for k, cid in enumerate(tracked_ids):
            if fielded_mask[r_i, k]:
                dots[cid] = round(float(Y[r_i, k]), 4)
        candidate_poll_dots.append(
            {
                "poll_id": row["poll_id"],
                "pollster": row["pollster"],
                "mid_date": row["mid_date"],
                "fieldwork_end": row["fieldwork_end"],
                "sample_size": int(row["sample_size"]),
                "shares": dots,
            }
        )

    # Add multivariate Student-t(5) national polling error to Election Day utilities
    rng = np.random.default_rng(random_seed + 1)
    nu_t = 5.0
    chi2 = rng.chisquare(df=nu_t, size=(n_total_draws, 1))
    z_err = rng.normal(0.0, 1.0, size=(n_total_draws, n_tracked))
    t_scale = np.sqrt(nu_t / chi2) * np.sqrt((nu_t - 2.0) / nu_t)
    # ~0.10 utility SD (~1.8-2.2pp national polling error on major candidates)
    u_elec_final = u_elec_post + z_err * t_scale * 0.10

    # Also build bloc-level trajectory & latest_latent from consensus ballot for backward compatibility
    consensus_indices = [id_to_idx[cid] for cid in CONSENSUS_BALLOT_BASE]
    u_cons = u_knots_post[:, :, consensus_indices]
    full_cons = np.concatenate([u_cons, np.zeros((n_total_draws, n_knots, 1))], axis=2)
    full_cons -= full_cons.max(axis=2, keepdims=True)
    p_cons = np.exp(full_cons)
    p_cons /= p_cons.sum(axis=2, keepdims=True)

    bloc_idx_map = {b: i for i, b in enumerate(blocs)}
    pi_bloc_knots = np.zeros((n_total_draws, n_knots, len(blocs)), dtype=float)
    for pos, cid in enumerate(CONSENSUS_BALLOT_BASE):
        b_i = bloc_idx_map[cand_by_id[cid]["bloc"]]
        pi_bloc_knots[:, :, b_i] += p_cons[:, :, pos]
    # Split 'other' proportionally into EXG (40%) and DIV (60%)
    pi_bloc_knots[:, :, bloc_idx_map["EXG"]] += p_cons[:, :, -1] * 0.40
    pi_bloc_knots[:, :, bloc_idx_map["DIV"]] += p_cons[:, :, -1] * 0.60

    bloc_trajectory: list[dict[str, Any]] = []
    for k_i, k_dt in enumerate(knot_dates):
        rec_b: dict[str, Any] = {
            "date": k_dt.strftime("%Y-%m-%d"),
            "is_forecast": bool(k_dt > max_poll_dt),
            "blocs": {},
        }
        for b_i, b in enumerate(blocs):
            vals = pi_bloc_knots[:, k_i, b_i]
            rec_b["blocs"][b] = {
                "median": round(float(np.median(vals)), 4),
                "q05": round(float(np.quantile(vals, 0.05)), 4),
                "q25": round(float(np.quantile(vals, 0.25)), 4),
                "q75": round(float(np.quantile(vals, 0.75)), 4),
                "q95": round(float(np.quantile(vals, 0.95)), 4),
            }
        bloc_trajectory.append(rec_b)

    # House effects in percentage points at latest poll knot (on consensus ballot)
    u_last_cons = u_knots_post[:, last_poll_knot - 1, :][:, consensus_indices]
    full_last = np.concatenate([u_last_cons, np.zeros((n_total_draws, 1))], axis=1)
    full_last -= full_last.max(axis=1, keepdims=True)
    p_last = np.exp(full_last)
    p_last /= p_last.sum(axis=1, keepdims=True)
    pi_last_bloc = np.zeros((n_total_draws, len(blocs)), dtype=float)
    for pos, cid in enumerate(CONSENSUS_BALLOT_BASE):
        pi_last_bloc[:, bloc_idx_map[cand_by_id[cid]["bloc"]]] += p_last[:, pos]
    pi_last_bloc[:, bloc_idx_map["EXG"]] += p_last[:, -1] * 0.40
    pi_last_bloc[:, bloc_idx_map["DIV"]] += p_last[:, -1] * 0.60

    he_proj_cons = he_proj[:, consensus_indices]
    house_effects_out: list[dict[str, Any]] = []
    he_mean_pp_by_pollster: dict[str, np.ndarray] = {}

    for p_i, p_name in enumerate(pollsters):
        shift_cons = he_post[:, p_i, :] @ he_proj_cons  # (D, M)
        full_p = np.concatenate([u_last_cons + shift_cons, np.zeros((n_total_draws, 1))], axis=1)
        full_p -= full_p.max(axis=1, keepdims=True)
        p_p = np.exp(full_p)
        p_p /= p_p.sum(axis=1, keepdims=True)
        pi_p_bloc = np.zeros((n_total_draws, len(blocs)), dtype=float)
        for pos, cid in enumerate(CONSENSUS_BALLOT_BASE):
            pi_p_bloc[:, bloc_idx_map[cand_by_id[cid]["bloc"]]] += p_p[:, pos]
        pi_p_bloc[:, bloc_idx_map["EXG"]] += p_p[:, -1] * 0.40
        pi_p_bloc[:, bloc_idx_map["DIV"]] += p_p[:, -1] * 0.60

        diff_pp = (pi_p_bloc - pi_last_bloc) * 100.0
        he_mean_pp_by_pollster[p_name] = diff_pp.mean(axis=0) / 100.0
        house_effects_out.append(
            {
                "pollster": p_name,
                "n_polls": int((df["pollster"] == p_name).sum()),
                "tau_mean_pp": round(float(np.mean(tau_post[:, p_i]) * 100.0), 2),
                "effects": {
                    b: {
                        "mean_pp": round(float(np.mean(diff_pp[:, b_i])), 2),
                        "median_pp": round(float(np.median(diff_pp[:, b_i])), 2),
                        "q05_pp": round(float(np.quantile(diff_pp[:, b_i], 0.05)), 2),
                        "q95_pp": round(float(np.quantile(diff_pp[:, b_i], 0.95)), 2),
                    }
                    for b_i, b in enumerate(blocs)
                },
            }
        )

    adjusted_polls: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        raw_vec = np.array([float(row[b]) for b in blocs], dtype=float)
        adj_vec = np.clip(raw_vec - he_mean_pp_by_pollster[row["pollster"]], 1e-4, 1.0)
        adj_vec /= adj_vec.sum()
        adjusted_polls.append(
            {
                "poll_id": row["poll_id"],
                "election": row["election"],
                "pollster": row["pollster"],
                "fieldwork_start": row["fieldwork_start"],
                "fieldwork_end": row["fieldwork_end"],
                "mid_date": row["mid_date"],
                "sample_size": int(row["sample_size"]),
                "effective_sample_size": int(row.get("effective_sample_size", row["sample_size"])),
                "mode": str(row.get("mode", "online")),
                "scenario": str(row.get("scenario", "baseline")),
                "source": row["source"],
                "raw": {b: round(float(raw_vec[k]), 4) for k, b in enumerate(blocs)},
                "adjusted": {b: round(float(adj_vec[k]), 4) for k, b in enumerate(blocs)},
            }
        )

    return {
        "tracked_ids": tracked_ids,
        "election_date": election_date,
        "knot_dates": [d.strftime("%Y-%m-%d") for d in knot_dates],
        "candidate_trajectory": trajectory,
        "candidate_polls": candidate_poll_dots,
        "u_elec_draws": u_elec_final,
        "trajectory": bloc_trajectory,
        "latest_latent": bloc_trajectory[last_poll_knot - 1],
        "fundamentals": fund,
        "house_effects": house_effects_out,
        "pollster_tau": [
            {"pollster": h["pollster"], "tau_mean_pp": h["tau_mean_pp"], "n_polls": h["n_polls"]}
            for h in house_effects_out
        ],
        "adjusted_polls": adjusted_polls,
        "diagnostics": diagnostics,
    }
