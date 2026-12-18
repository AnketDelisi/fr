"""Phase 2 PyMC Bayesian State-Space Model:
- Structural fundamentals prior + Reverse Random Walk anchored at Election Day
- Correlated multivariate simplex dynamics via LKJCholeskyCov
- Hierarchical pollster house effects (pooled with historical priors),
  candidate-within-bloc scenario effects, and methodology/mode effects
- Joint R1 + R2 head-to-head likelihood estimating vote transfers from data
- Multivariate Student-t national polling error at Election Day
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

# Safe PyTensor & Numba caching inside project-local hidden dirs (avoids Windows C:\ drive parsing issues)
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

from model.bayesian.diagnostics import compute_mcmc_diagnostics  # noqa: E402
from model.bayesian.fundamentals import compute_fundamentals_prior  # noqa: E402
from model.config import HISTORICAL_DIR, REFERENCE_DIR, ModelConfig, load_config  # noqa: E402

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


def _load_historical_house_priors(
    pollsters: list[str],
    non_ref_blocs: list[str],
) -> np.ndarray:
    """Load centered empirical ALR house-effect offsets (preferring 2017/2022/2024 historical calibration)."""
    hist_path = HISTORICAL_DIR / "polls" / "empirical_house_priors.json"
    path = hist_path if hist_path.exists() else (REFERENCE_DIR / "historical_house_priors.json")
    mat = np.zeros((len(pollsters), len(non_ref_blocs)), dtype=float)
    if not path.exists() or len(pollsters) < 2:
        return mat
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f).get("pollsters", {})
    for i, p in enumerate(pollsters):
        p_map = raw.get(p, {})
        for j, b in enumerate(non_ref_blocs):
            mat[i, j] = float(p_map.get(b, 0.0))
    mat -= mat.mean(axis=0, keepdims=True)
    return mat


def _date_interpolation_indices(
    target_dates: pd.Series,
    knot_dates: pd.DatetimeIndex,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (left_idx, right_idx, right_weight) for linear interpolation along knots."""
    t_days = (pd.to_datetime(target_dates) - knot_dates[0]).dt.total_seconds().to_numpy() / 86400.0
    k_days = (knot_dates - knot_dates[0]).total_seconds().to_numpy() / 86400.0
    t_days = np.clip(t_days, k_days[0], k_days[-1])

    right_idx = np.searchsorted(k_days, t_days, side="right")
    right_idx = np.clip(right_idx, 1, len(k_days) - 1)
    left_idx = right_idx - 1
    denom = np.maximum(k_days[right_idx] - k_days[left_idx], 1e-6)
    w_right = np.clip((t_days - k_days[left_idx]) / denom, 0.0, 1.0)
    return left_idx, right_idx, w_right


def fit_state_space_model(
    polls_df: pd.DataFrame,
    election_date: str,
    election_type: str = "presidential_r1",
    r2_polls_df: pd.DataFrame | None = None,
    prior_shares: dict[str, float] | None = None,
    config: ModelConfig | None = None,
    draws: int = 350,
    tune: int = 350,
    chains: int = 2,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Fit Phase 2 PyMC reverse-random-walk state-space model with LKJ & joint R1+R2."""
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
    max_poll_dt = mid_dates.max()
    elec_dt = pd.to_datetime(election_date)
    end_dt = max(max_poll_dt, elec_dt)

    # Bi-weekly (14-day) knot grid ending exactly at end_dt (Election Day)
    total_days = max(14, int((end_dt - min_dt).days))
    n_knots = max(3, int(np.ceil(total_days / 14.0)) + 1)
    knot_dates = pd.date_range(start=min_dt, end=end_dt, periods=n_knots)

    left_idx, right_idx, w_right = _date_interpolation_indices(df["mid_date"], knot_dates)
    w_left = 1.0 - w_right

    # Index pollsters, scenarios, and modes
    pollsters = sorted(df["pollster"].unique().tolist())
    n_pollsters = len(pollsters)
    pollster_idx = np.array([pollsters.index(p) for p in df["pollster"]], dtype=int)

    scen_series = df["scenario"].fillna("baseline").astype(str) if "scenario" in df.columns else pd.Series(["baseline"] * len(df))
    scen_counts = scen_series.value_counts()
    scen_series = scen_series.where(scen_series.map(scen_counts) >= 4, "other_scenarios")
    scenarios = sorted(scen_series.unique().tolist())
    n_scenarios = len(scenarios)
    scen_idx = np.array([scenarios.index(s) for s in scen_series], dtype=int)

    modes_raw = df["mode"].fillna("online").astype(str) if "mode" in df.columns else pd.Series(["online"] * len(df))
    non_ref_modes = sorted([m for m in modes_raw.unique().tolist() if m != "online"])
    all_modes = ["online"] + non_ref_modes
    mode_idx = np.array([all_modes.index(m) for m in modes_raw], dtype=int)

    Y = df[blocs].to_numpy(dtype=float)
    eff_col = "effective_sample_size" if "effective_sample_size" in df.columns else "sample_size"
    sample_sizes = np.maximum(150.0, pd.to_numeric(df[eff_col], errors="coerce").fillna(df["sample_size"]).to_numpy(dtype=float))

    # Structural Fundamentals Prior at Election Day
    fund_key = "legislative_r1" if "legislative" in election_type else "presidential_r1"
    fund = compute_fundamentals_prior(election=fund_key, config=cfg)
    if prior_shares is not None:
        p0 = np.clip(np.array([prior_shares[b] for b in blocs], dtype=float), 1e-3, 1.0)
        p0 /= p0.sum()
        custom_alr = np.log([p0[blocs.index(b)] / p0[ref_idx] for b in non_ref_blocs])
        fund_alr_mean = 0.7 * fund["alr_mean"] + 0.3 * custom_alr
    else:
        fund_alr_mean = fund["alr_mean"]
    fund_alr_sd = fund["alr_sd"]

    # Historical pollster house priors
    he_prior_centered = _load_historical_house_priors(pollsters, non_ref_blocs)

    # Prepare optional R2 head-to-head data
    has_r2 = r2_polls_df is not None and not r2_polls_df.empty
    if has_r2:
        r2_df = r2_polls_df.sort_values("mid_date").reset_index(drop=True)
        r2_l_idx, r2_r_idx, r2_w_r = _date_interpolation_indices(r2_df["mid_date"], knot_dates)
        r2_w_l = 1.0 - r2_w_r
        r2_a_idx = np.array([blocs.index(b) for b in r2_df["bloc_a"]], dtype=int)
        r2_b_idx = np.array([blocs.index(b) for b in r2_df["bloc_b"]], dtype=int)
        r2_y_a = r2_df["share_a"].to_numpy(dtype=float)
        r2_eff_col = "effective_sample_size" if "effective_sample_size" in r2_df.columns else "sample_size"
        r2_n = np.maximum(150.0, pd.to_numeric(r2_df[r2_eff_col], errors="coerce").fillna(r2_df["sample_size"]).to_numpy(dtype=float))
        r2_obs_sd = np.sqrt(np.clip(r2_y_a * (1.0 - r2_y_a), 0.05, 0.25) / r2_n + 0.012**2)

        pos_vec = np.array([cfg.ideological_positions[b] for b in blocs], dtype=float)
        is_far_right_vec = np.array([1.0 if b in ("RN", "REC") else 0.0 for b in blocs], dtype=float)
        is_anti_rn_vec = np.array([1.0 if b in ("SOC_ECO", "CEN", "LR") else (0.5 if b == "LFI" else 0.0) for b in blocs], dtype=float)
        rn_rec_idx_set = (blocs.index("RN"), blocs.index("REC"))

    with pm.Model() as model:
        # 1. Forward non-centered correlated RW anchored at Election Day via fundamentals likelihood
        # Mathematically equivalent to a reverse random walk from mu_elec, with vastly better NUTS geometry
        init_alr = pm.Normal("init_alr", mu=fund_alr_mean, sigma=1.25, shape=(n_alr,))

        # 2. Correlated Multivariate Simplex Dynamics (LKJ prior with zero-avoiding Gamma scale)
        chol, rw_corr, rw_stds = pm.LKJCholeskyCov(
            "rw_chol",
            n=n_alr,
            eta=3.0,
            sd_dist=pm.Gamma.dist(alpha=3.0, beta=110.0),
            compute_corr=True,
        )
        z_steps = pm.Normal("z_steps", mu=0.0, sigma=1.0, shape=(n_knots - 1, n_alr))
        innovations = pt.dot(z_steps, chol.T)  # (n_knots - 1, n_alr)
        mu_knots = pm.Deterministic(
            "mu_knots",
            pt.concatenate([init_alr[None, :], init_alr[None, :] + pt.cumsum(innovations, axis=0)], axis=0),
        )
        mu_elec = pm.Deterministic("mu_elec", mu_knots[-1])

        # Structural Election Day fundamentals anchor (dominates far out, polls dominate near Election Day)
        pm.Normal("fundamentals_anchor", mu=mu_elec, sigma=fund_alr_sd, observed=fund_alr_mean)

        # 3. Pollster house effects partially pooled with empirical 2017/2022/2024 priors
        if n_pollsters >= 2:
            he_raw = pm.ZeroSumNormal("house_effect_raw", sigma=0.11, shape=(n_alr, n_pollsters))
            house_effect = pm.Deterministic("house_effect", 0.35 * he_prior_centered + he_raw.T)
        else:
            house_effect = pt.zeros((1, n_alr))

        # 4. Hierarchical candidate-within-bloc scenario effects
        if n_scenarios >= 2:
            sigma_scen = pm.HalfNormal("sigma_scen", sigma=0.06)
            scen_raw = pm.ZeroSumNormal("scen_raw", sigma=1.0, shape=(n_alr, n_scenarios))
            scen_effect = pm.Deterministic("scen_effect", sigma_scen * scen_raw.T)
        else:
            scen_effect = pt.zeros((1, n_alr))

        # 5. Methodology / mode effects (relative to "online")
        if len(non_ref_modes) >= 1:
            mode_raw = pm.Normal("mode_effect_raw", mu=0.0, sigma=0.045, shape=(len(non_ref_modes), n_alr))
            mode_effect = pm.Deterministic(
                "mode_effect",
                pt.concatenate([pt.zeros((1, n_alr)), mode_raw], axis=0),
            )
        else:
            mode_effect = pt.zeros((1, n_alr))

        tau_pollster = pm.HalfNormal("tau_pollster", sigma=0.012, shape=(n_pollsters,))

        # Linearly interpolate latent ALR at each poll's mid_date
        mu_poll_latent = (
            mu_knots[left_idx] * w_left[:, None]
            + mu_knots[right_idx] * w_right[:, None]
        )
        poll_alr = (
            mu_poll_latent
            + house_effect[pollster_idx]
            + scen_effect[scen_idx]
            + mode_effect[mode_idx]
        )
        theta_poll = _alr_to_simplex_pt(poll_alr, ref_idx=ref_idx, n_blocs=n_blocs)

        sampling_var = theta_poll * (1.0 - theta_poll) / sample_sizes[:, None]
        raw_sigma = pt.sqrt(sampling_var + (tau_pollster[pollster_idx, None] ** 2) + 1e-6)
        # Do not penalize blocs omitted in a poll scenario (where normalized share hits epsilon 1e-4)
        unfielded_mask = Y <= 5e-4
        obs_sigma = pt.switch(unfielded_mask, 2.0, raw_sigma)

        pm.StudentT("y_obs", nu=7.0, mu=theta_poll, sigma=obs_sigma, observed=Y)

        # 6. Joint Presidential R1 + R2 likelihood
        if has_r2:
            fr_strength = pm.Normal("fr_strength", mu=0.11, sigma=0.04)
            r2_temp_log = pm.Normal("r2_temp_log", mu=float(np.log(0.24)), sigma=0.10)
            r2_rn_shift = pm.Deterministic("r2_rn_shift", pt.zeros((), dtype="float64"))

            temp = pt.exp(r2_temp_log)
            mu_r2_ctx = mu_knots[r2_l_idx] * r2_w_l[:, None] + mu_knots[r2_r_idx] * r2_w_r[:, None]
            pi_r2_ctx = _alr_to_simplex_pt(mu_r2_ctx, ref_idx=ref_idx, n_blocs=n_blocs)  # (M, K)

            # Precompute static pairwise distance & Front Républicain indicators (M, K)
            pos_pt = pt.as_tensor_variable(pos_vec)
            pos_a = pos_pt[r2_a_idx][:, None]
            pos_b = pos_pt[r2_b_idx][:, None]
            d_a = pt.abs(pos_pt[None, :] - pos_a)
            d_b = pt.abs(pos_pt[None, :] - pos_b)

            fr_vec_pt = pt.as_tensor_variable(is_far_right_vec)
            anti_pt = pt.as_tensor_variable(is_anti_rn_vec)
            a_is_fr = fr_vec_pt[r2_a_idx][:, None]
            b_is_fr = fr_vec_pt[r2_b_idx][:, None]

            # Boost opposing non-far-right finalist when facing RN/REC
            logit_a = -d_a / temp + (b_is_fr * (1.0 - a_is_fr)) * anti_pt[None, :] * (fr_strength * 2.5)
            logit_b = -d_b / temp + (a_is_fr * (1.0 - b_is_fr)) * anti_pt[None, :] * (fr_strength * 2.5)

            # Direct RN tilt shift when one finalist is RN/REC
            logit_a = logit_a + a_is_fr * (1.0 - b_is_fr) * r2_rn_shift
            logit_b = logit_b + b_is_fr * (1.0 - a_is_fr) * r2_rn_shift

            p_choose_a = pm.math.sigmoid(logit_a - logit_b)
            min_d = pt.minimum(d_a, d_b)
            retention = pt.clip(0.94 - 0.20 * (min_d / 0.45), 0.40, 0.95)

            # Finalists retain 95% of their own voters
            m_range = pt.arange(len(r2_df))
            mask_a = pt.zeros_like(pi_r2_ctx)
            mask_a = pt.set_subtensor(mask_a[m_range, r2_a_idx], 1.0)
            mask_b = pt.zeros_like(pi_r2_ctx)
            mask_b = pt.set_subtensor(mask_b[m_range, r2_b_idx], 1.0)

            w_a = (1.0 - mask_a - mask_b) * (retention * p_choose_a) + mask_a * 0.95 + mask_b * 0.01
            w_b = (1.0 - mask_a - mask_b) * (retention * (1.0 - p_choose_a)) + mask_b * 0.95 + mask_a * 0.01

            votes_a = pt.sum(pi_r2_ctx * w_a, axis=1)
            votes_b = pt.sum(pi_r2_ctx * w_b, axis=1)
            pred_share_a = votes_a / pt.maximum(votes_a + votes_b, 1e-6)

            pm.StudentT("y_r2_obs", nu=7.0, mu=pred_share_a, sigma=r2_obs_sd, observed=r2_y_a)

        try:
            idata = pm.sample(
                draws=draws,
                tune=tune,
                chains=chains,
                cores=1,
                nuts_sampler="nutpie",
                target_accept=0.92,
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
                target_accept=0.92,
                progressbar=False,
                random_seed=random_seed,
            )

    diagnostics = compute_mcmc_diagnostics(idata)

    # Extract flattened posterior draws
    mu_knots_post = np.asarray(idata.posterior["mu_knots"]).reshape(-1, n_knots, n_alr)
    mu_elec_post = np.asarray(idata.posterior["mu_elec"]).reshape(-1, n_alr)
    rw_corr_post = np.asarray(idata.posterior["rw_chol_corr"]).reshape(-1, n_alr, n_alr)
    tau_post = np.asarray(idata.posterior["tau_pollster"]).reshape(-1, n_pollsters)
    n_total_draws = mu_knots_post.shape[0]

    if n_pollsters >= 2:
        he_post = np.asarray(idata.posterior["house_effect"]).reshape(-1, n_pollsters, n_alr)
    else:
        he_post = np.zeros((n_total_draws, 1, n_alr), dtype=float)

    if n_scenarios >= 2:
        scen_post = np.asarray(idata.posterior["scen_effect"]).reshape(-1, n_scenarios, n_alr)
    else:
        scen_post = np.zeros((n_total_draws, 1, n_alr), dtype=float)

    if len(non_ref_modes) >= 1:
        mode_post = np.asarray(idata.posterior["mode_effect"]).reshape(-1, len(all_modes), n_alr)
    else:
        mode_post = np.zeros((n_total_draws, 1, n_alr), dtype=float)

    pi_knots_post = _alr_to_simplex_np(mu_knots_post, ref_idx=ref_idx)

    # Split trajectory up to latest poll date ("nowcast") and full path to Election Day
    last_poll_knot = int(np.searchsorted(knot_dates, max_poll_dt, side="right"))
    last_poll_knot = int(np.clip(last_poll_knot, 1, n_knots))

    trajectory: list[dict[str, Any]] = []
    for k_i, k_dt in enumerate(knot_dates):
        rec: dict[str, Any] = {
            "date": k_dt.strftime("%Y-%m-%d"),
            "is_forecast": bool(k_dt > max_poll_dt),
            "blocs": {},
        }
        for b_i, b in enumerate(blocs):
            vals = pi_knots_post[:, k_i, b_i]
            rec["blocs"][b] = {
                "median": round(float(np.median(vals)), 4),
                "q05": round(float(np.quantile(vals, 0.05)), 4),
                "q25": round(float(np.quantile(vals, 0.25)), 4),
                "q75": round(float(np.quantile(vals, 0.75)), 4),
                "q95": round(float(np.quantile(vals, 0.95)), 4),
            }
        trajectory.append(rec)

    latest_latent = trajectory[last_poll_knot - 1]
    mu_last_poll = mu_knots_post[:, last_poll_knot - 1, :]
    pi_last_poll = pi_knots_post[:, last_poll_knot - 1, :]

    # House effects in percentage points
    house_effects_out: list[dict[str, Any]] = []
    he_mean_pp_by_pollster: dict[str, np.ndarray] = {}
    for p_i, p_name in enumerate(pollsters):
        pi_p = _alr_to_simplex_np(mu_last_poll + he_post[:, p_i, :], ref_idx=ref_idx)
        diff_pp = (pi_p - pi_last_poll) * 100.0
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

    # Candidate-within-bloc scenario effects in percentage points
    scenario_effects_out: list[dict[str, Any]] = []
    for s_i, s_name in enumerate(scenarios):
        pi_s = _alr_to_simplex_np(mu_last_poll + scen_post[:, s_i, :], ref_idx=ref_idx)
        diff_pp = (pi_s - pi_last_poll) * 100.0
        scenario_effects_out.append(
            {
                "scenario": s_name,
                "n_polls": int((scen_series == s_name).sum()),
                "effects_pp": {b: round(float(np.mean(diff_pp[:, b_i])), 2) for b_i, b in enumerate(blocs)},
            }
        )

    # Mode effects in percentage points
    mode_effects_out: list[dict[str, Any]] = []
    for m_i, m_name in enumerate(all_modes):
        pi_m = _alr_to_simplex_np(mu_last_poll + mode_post[:, m_i, :], ref_idx=ref_idx)
        diff_pp = (pi_m - pi_last_poll) * 100.0
        mode_effects_out.append(
            {
                "mode": m_name,
                "n_polls": int((modes_raw == m_name).sum()),
                "effects_pp": {b: round(float(np.mean(diff_pp[:, b_i])), 2) for b_i, b in enumerate(blocs)},
            }
        )

    # Bias-adjusted polls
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

    # Heavy-tailed Multivariate Student-t (nu=5) National Polling Error at Election Day
    rng = np.random.default_rng(random_seed + 1)
    mean_corr = rw_corr_post.mean(axis=0)
    # Ensure SPD for Cholesky
    eigvals, eigvecs = np.linalg.eigh(mean_corr)
    eigvals = np.maximum(eigvals, 1e-4)
    corr_spd = (eigvecs * eigvals) @ eigvecs.T
    L_corr = np.linalg.cholesky(corr_spd)

    nat_err_sd = cfg.turnout_retention_matrix.get("national_polling_error_sd", 0.018)
    # Scale to ALR-space (~0.09 SD for major blocs -> ~1.8pp on simplex)
    alr_err_scale = nat_err_sd * 5.0
    nu_t = 5.0
    chi2_draws = rng.chisquare(df=nu_t, size=(n_total_draws, 1))
    z_norm = rng.normal(0.0, 1.0, size=(n_total_draws, n_alr))
    t_scale = np.sqrt(nu_t / chi2_draws)
    # Normalize variance of Student-t(5) by sqrt((nu-2)/nu) so marginal SD matches target
    mvt_err = (z_norm @ L_corr.T) * t_scale * np.sqrt((nu_t - 2.0) / nu_t) * alr_err_scale

    mu_elec_noisy = mu_elec_post + mvt_err
    pi_elec_final = _alr_to_simplex_np(mu_elec_noisy, ref_idx=ref_idx)

    # Extract posterior R2 transfer parameters if jointly fitted
    r2_posterior_params = None
    if has_r2 and "fr_strength" in idata.posterior:
        r2_posterior_params = {
            "fr_strength": np.asarray(idata.posterior["fr_strength"]).ravel(),
            "r2_temp": np.exp(np.asarray(idata.posterior["r2_temp_log"]).ravel()),
            "r2_rn_shift": np.asarray(idata.posterior["r2_rn_shift"]).ravel(),
        }

    # Summarize cross-bloc correlations (top absolute pairs)
    corr_pairs: list[dict[str, Any]] = []
    for i in range(n_alr):
        for j in range(i + 1, n_alr):
            corr_pairs.append(
                {
                    "bloc_a": non_ref_blocs[i],
                    "bloc_b": non_ref_blocs[j],
                    "corr": round(float(mean_corr[i, j]), 3),
                }
            )
    corr_pairs.sort(key=lambda x: abs(x["corr"]), reverse=True)

    return {
        "election_date": election_date,
        "knot_dates": [d.strftime("%Y-%m-%d") for d in knot_dates],
        "trajectory": trajectory,
        "latest_latent": latest_latent,
        "fundamentals": fund,
        "cross_bloc_correlations": corr_pairs[:8],
        "house_effects": house_effects_out,
        "pollster_tau": [
            {"pollster": h["pollster"], "tau_mean_pp": h["tau_mean_pp"], "n_polls": h["n_polls"]}
            for h in house_effects_out
        ],
        "scenario_effects": scenario_effects_out,
        "mode_effects": mode_effects_out,
        "adjusted_polls": adjusted_polls,
        "election_day_draws": pi_elec_final,
        "r2_posterior_params": r2_posterior_params,
        "diagnostics": diagnostics,
    }
