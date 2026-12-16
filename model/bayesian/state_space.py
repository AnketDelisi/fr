"""PyMC Bayesian state-space polling aggregation & house-effect model."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from typing import Any

import numpy as np
import pandas as pd

# Configure PyTensor/Numba caches into a writable temp directory BEFORE importing pymc
if shutil.which("g++") is None or "PYTENSOR_FLAGS" not in os.environ:
    _pt_cache = os.path.join(tempfile.gettempdir(), "adfr_pytensor_cache").replace("\\", "/")
    os.makedirs(_pt_cache, exist_ok=True)
    os.environ.setdefault("PYTENSOR_FLAGS", f"cxx=,base_compiledir={_pt_cache}")

_nb_cache = os.path.join(tempfile.gettempdir(), "adfr_numba_cache")
os.makedirs(_nb_cache, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", _nb_cache)

import pymc as pm  # noqa: E402
import pytensor.tensor as pt  # noqa: E402

from model.bayesian.diagnostics import compute_mcmc_diagnostics  # noqa: E402
from model.config import ModelConfig, load_config  # noqa: E402

logger = logging.getLogger(__name__)


def _alr_to_simplex_np(alr: np.ndarray, ref_idx: int) -> np.ndarray:
    """Convert ALR array (..., K-1) to simplex array (..., K) inserting 0 at ref_idx."""
    shape_prefix = alr.shape[:-1]
    k_minus_1 = alr.shape[-1]
    full = np.zeros((*shape_prefix, k_minus_1 + 1), dtype=float)
    non_ref_indices = [i for i in range(k_minus_1 + 1) if i != ref_idx]
    full[..., non_ref_indices] = alr
    full -= full.max(axis=-1, keepdims=True)
    exp_full = np.exp(full)
    return exp_full / exp_full.sum(axis=-1, keepdims=True)


def _alr_to_simplex_pt(alr: pt.TensorVariable, ref_idx: int, n_blocs: int) -> pt.TensorVariable:
    """PyTensor ALR (..., K-1) -> softmax simplex (..., K)."""
    parts = []
    alr_col = 0
    zero_col = pt.zeros_like(alr[..., :1])
    for idx in range(n_blocs):
        if idx == ref_idx:
            parts.append(zero_col)
        else:
            parts.append(alr[..., alr_col : alr_col + 1])
            alr_col += 1
    full = pt.concatenate(parts, axis=-1)
    return pm.math.softmax(full, axis=-1)


def fit_state_space_model(
    polls_df: pd.DataFrame,
    election_date: str,
    prior_shares: dict[str, float] | None = None,
    config: ModelConfig | None = None,
    draws: int = 300,
    tune: int = 300,
    chains: int = 2,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Fit a PyMC Bayesian dynamic state-space model with pollster house effects.

    Returns posterior trajectories, house effects in percentage points,
    bias-adjusted polls, Election Day forward-projected draws, and MCMC diagnostics.
    """
    cfg = config or load_config()
    blocs = list(cfg.bloc_ids)
    n_blocs = len(blocs)
    ref_bloc = cfg.reference_bloc
    ref_idx = blocs.index(ref_bloc)
    non_ref_blocs = [b for b in blocs if b != ref_bloc]
    n_alr = n_blocs - 1

    if polls_df.empty:
        raise ValueError("Cannot fit state-space model on an empty polling DataFrame.")

    df = polls_df.sort_values("mid_date").reset_index(drop=True)
    mid_dates = pd.to_datetime(df["mid_date"])
    min_dt = mid_dates.min()
    max_dt = mid_dates.max()
    elec_dt = pd.to_datetime(election_date)

    # Weekly knots from first poll through last poll
    n_weeks = max(2, int(np.ceil((max_dt - min_dt).days / 7.0)) + 1)
    week_dates = [min_dt + pd.Timedelta(days=7 * w) for w in range(n_weeks)]
    week_idx = np.clip(np.round((mid_dates - min_dt).dt.days / 7.0).astype(int).to_numpy(), 0, n_weeks - 1)

    pollsters = sorted(df["pollster"].unique().tolist())
    n_pollsters = len(pollsters)
    pollster_idx = np.array([pollsters.index(p) for p in df["pollster"]], dtype=int)

    Y = df[blocs].to_numpy(dtype=float)
    sample_sizes = df["sample_size"].to_numpy(dtype=float)

    # Prior ALR logits from config or first few polls
    if prior_shares is None:
        p0 = np.clip(Y[: min(3, len(Y))].mean(axis=0), 1e-3, 1.0)
    else:
        p0 = np.clip(np.array([prior_shares[b] for b in blocs], dtype=float), 1e-3, 1.0)
    p0 /= p0.sum()
    prior_alr = np.log([p0[blocs.index(b)] / p0[ref_idx] for b in non_ref_blocs])

    with pm.Model() as model:
        init_alr = pm.Normal("init_alr", mu=prior_alr, sigma=0.55, shape=(n_alr,))
        sigma_rw = pm.HalfNormal("sigma_rw", sigma=0.04, shape=(n_alr,))
        step_raw = pm.Normal("step_raw", mu=0.0, sigma=1.0, shape=(n_weeks - 1, n_alr))
        steps = step_raw * sigma_rw[None, :]
        mu_alr = pm.Deterministic(
            "mu_alr",
            pt.concatenate([init_alr[None, :], init_alr[None, :] + pt.cumsum(steps, axis=0)], axis=0),
        )

        if n_pollsters >= 2:
            # ZeroSumNormal sums over the last axis -> shape (n_alr, n_pollsters), then transpose
            he_t = pm.ZeroSumNormal("house_effect_raw", sigma=0.14, shape=(n_alr, n_pollsters))
            house_effect = pm.Deterministic("house_effect", he_t.T)
        else:
            house_effect = pt.zeros((1, n_alr))

        tau_pollster = pm.HalfNormal("tau_pollster", sigma=0.012, shape=(n_pollsters,))

        poll_alr = mu_alr[week_idx] + house_effect[pollster_idx]
        theta_poll = _alr_to_simplex_pt(poll_alr, ref_idx=ref_idx, n_blocs=n_blocs)

        sampling_var = theta_poll * (1.0 - theta_poll) / sample_sizes[:, None]
        obs_sigma = pt.sqrt(sampling_var + (tau_pollster[pollster_idx, None] ** 2) + 1e-6)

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
            logger.warning("nutpie sampler unavailable (%s); falling back to PyMC NUTS.", exc)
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

    # Flatten chains x draws -> N_draws
    mu_alr_post = np.asarray(idata.posterior["mu_alr"]).reshape(-1, n_weeks, n_alr)
    sigma_rw_post = np.asarray(idata.posterior["sigma_rw"]).reshape(-1, n_alr)
    tau_post = np.asarray(idata.posterior["tau_pollster"]).reshape(-1, n_pollsters)
    if n_pollsters >= 2:
        he_post = np.asarray(idata.posterior["house_effect"]).reshape(-1, n_pollsters, n_alr)
    else:
        he_post = np.zeros((mu_alr_post.shape[0], 1, n_alr), dtype=float)

    n_total_draws = mu_alr_post.shape[0]
    pi_post = _alr_to_simplex_np(mu_alr_post, ref_idx=ref_idx)  # (N_draws, n_weeks, K)

    # Weekly trajectory summary
    trajectory: list[dict[str, Any]] = []
    for w_i, w_dt in enumerate(week_dates):
        rec: dict[str, Any] = {"date": w_dt.strftime("%Y-%m-%d"), "blocs": {}}
        for k, b in enumerate(blocs):
            vals = pi_post[:, w_i, k]
            rec["blocs"][b] = {
                "median": round(float(np.median(vals)), 4),
                "q05": round(float(np.quantile(vals, 0.05)), 4),
                "q25": round(float(np.quantile(vals, 0.25)), 4),
                "q75": round(float(np.quantile(vals, 0.75)), 4),
                "q95": round(float(np.quantile(vals, 0.95)), 4),
            }
        trajectory.append(rec)

    latest_latent = trajectory[-1]

    # House effects in percentage points at latest week
    mu_last = mu_alr_post[:, -1, :]  # (N_draws, n_alr)
    pi_last = pi_post[:, -1, :]       # (N_draws, K)

    house_effects_out: list[dict[str, Any]] = []
    he_mean_pp_by_pollster: dict[str, np.ndarray] = {}

    for p_i, p_name in enumerate(pollsters):
        pi_pollster = _alr_to_simplex_np(mu_last + he_post[:, p_i, :], ref_idx=ref_idx)  # (N_draws, K)
        diff_pp = (pi_pollster - pi_last) * 100.0  # percentage points
        he_mean_pp_by_pollster[p_name] = diff_pp.mean(axis=0) / 100.0
        bloc_effects = {}
        for k, b in enumerate(blocs):
            col = diff_pp[:, k]
            bloc_effects[b] = {
                "mean_pp": round(float(np.mean(col)), 2),
                "median_pp": round(float(np.median(col)), 2),
                "q05_pp": round(float(np.quantile(col, 0.05)), 2),
                "q95_pp": round(float(np.quantile(col, 0.95)), 2),
            }
        house_effects_out.append(
            {
                "pollster": p_name,
                "n_polls": int((df["pollster"] == p_name).sum()),
                "tau_mean_pp": round(float(np.mean(tau_post[:, p_i]) * 100.0), 2),
                "effects": bloc_effects,
            }
        )

    pollster_tau_out = [
        {"pollster": p["pollster"], "tau_mean_pp": p["tau_mean_pp"], "n_polls": p["n_polls"]}
        for p in house_effects_out
    ]

    # Bias-adjusted poll table
    adjusted_polls: list[dict[str, Any]] = []
    for idx_row, row in df.iterrows():
        raw_vec = np.array([float(row[b]) for b in blocs], dtype=float)
        bias_vec = he_mean_pp_by_pollster[row["pollster"]]
        adj_vec = np.clip(raw_vec - bias_vec, 1e-4, 1.0)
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
                "source": row["source"],
                "raw": {b: round(float(raw_vec[k]), 4) for k, b in enumerate(blocs)},
                "adjusted": {b: round(float(adj_vec[k]), 4) for k, b in enumerate(blocs)},
            }
        )

    # Forward-project posterior draws from last polling week to Election Day
    rng = np.random.default_rng(random_seed + 1)
    days_remaining = max(0.0, float((elec_dt - week_dates[-1]).days))
    weeks_remaining = days_remaining / 7.0
    eff_weeks = min(weeks_remaining, 22.0)  # damped horizon to reflect structural campaign anchor

    if eff_weeks > 0.0:
        z_rw = rng.normal(0.0, 1.0, size=(n_total_draws, n_alr))
        alr_elec = mu_last + np.sqrt(eff_weeks) * sigma_rw_post * z_rw
    else:
        alr_elec = mu_last.copy()

    pi_elec = _alr_to_simplex_np(alr_elec, ref_idx=ref_idx)

    # Add calibrated national systematic polling error (e.g. 2022 late swings)
    nat_err_sd = cfg.turnout_retention_matrix.get("national_polling_error_sd", 0.018)
    nat_err = rng.normal(0.0, nat_err_sd, size=(n_total_draws, n_blocs))
    # Scale error proportionally so small parties don't get oversized shocks
    scale_factor = np.sqrt(np.clip(pi_elec, 0.01, 1.0) / 0.18)
    pi_elec_final = np.clip(pi_elec + nat_err * scale_factor, 1e-4, 0.85)
    pi_elec_final /= pi_elec_final.sum(axis=1, keepdims=True)

    return {
        "election_date": election_date,
        "week_dates": [d.strftime("%Y-%m-%d") for d in week_dates],
        "trajectory": trajectory,
        "latest_latent": latest_latent,
        "house_effects": house_effects_out,
        "pollster_tau": pollster_tau_out,
        "adjusted_polls": adjusted_polls,
        "election_day_draws": pi_elec_final,
        "diagnostics": diagnostics,
    }
