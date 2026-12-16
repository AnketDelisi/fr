"""MCMC convergence diagnostics using ArviZ."""

from __future__ import annotations

from typing import Any
import arviz as az
import numpy as np


def compute_mcmc_diagnostics(idata: az.InferenceData) -> dict[str, Any]:
    """Compute R-hat, bulk/tail ESS, divergence count, and overall health check."""
    candidate_vars = [
        "mu_elec",
        "rw_chol_stds",
        "house_effect",
        "tau_pollster",
        "sigma_scen",
        "fr_strength",
        "r2_temp_log",
    ]
    var_names = [v for v in candidate_vars if v in idata.posterior]
    if not var_names:
        var_names = [v for v in idata.posterior.data_vars if not v.endswith("_corr") and "raw" not in v]

    rhat_ds = az.rhat(idata, var_names=var_names)
    ess_bulk_ds = az.ess(idata, var_names=var_names, method="bulk")
    ess_tail_ds = az.ess(idata, var_names=var_names, method="tail")

    rhat_vals = np.concatenate([np.asarray(rhat_ds[v]).ravel() for v in rhat_ds.data_vars])
    ess_bulk_vals = np.concatenate([np.asarray(ess_bulk_ds[v]).ravel() for v in ess_bulk_ds.data_vars])
    ess_tail_vals = np.concatenate([np.asarray(ess_tail_ds[v]).ravel() for v in ess_tail_ds.data_vars])

    rhat_vals = rhat_vals[np.isfinite(rhat_vals)]
    ess_bulk_vals = ess_bulk_vals[np.isfinite(ess_bulk_vals)]
    ess_tail_vals = ess_tail_vals[np.isfinite(ess_tail_vals)]

    max_rhat = float(np.max(rhat_vals)) if rhat_vals.size else 1.0
    min_ess_bulk = float(np.min(ess_bulk_vals)) if ess_bulk_vals.size else 0.0
    min_ess_tail = float(np.min(ess_tail_vals)) if ess_tail_vals.size else 0.0

    divergences = 0
    if hasattr(idata, "sample_stats") and "diverging" in idata.sample_stats:
        divergences = int(np.asarray(idata.sample_stats["diverging"]).sum())

    n_chains = int(idata.posterior.sizes.get("chain", 1))
    n_draws = int(idata.posterior.sizes.get("draw", 0))

    status = "pass"
    if max_rhat > 1.05 or min_ess_bulk < 120 or divergences > max(5, int(0.02 * n_chains * n_draws)):
        status = "warn"

    return {
        "status": status,
        "max_rhat": round(max_rhat, 4),
        "min_ess_bulk": round(min_ess_bulk, 1),
        "min_ess_tail": round(min_ess_tail, 1),
        "divergences": divergences,
        "chains": n_chains,
        "draws_per_chain": n_draws,
        "total_draws": n_chains * n_draws,
    }
