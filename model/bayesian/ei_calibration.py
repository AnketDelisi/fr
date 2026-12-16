"""Commune-level Ecological Inference (EI) calibration for Round 2 report de voix."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any
import numpy as np
from scipy.optimize import nnls

from model.config import HISTORICAL_DIR, REFERENCE_DIR, ModelConfig, load_config
from model.ingest.schema import validate_election_results_df

logger = logging.getLogger(__name__)


def calibrate_ei_from_communes(
    config: ModelConfig | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Fit regularized NNLS ecological inference on 2022 Presidential commune R1->R2 tables.

    Falls back gracefully to existing calibrated r2_transfers_ei.json when commune-level
    R1 & R2 tables are not both present locally.
    """
    cfg = config or load_config()
    target_path = output_path or (REFERENCE_DIR / "r2_transfers_ei.json")
    with target_path.open("r", encoding="utf-8") as f:
        base_ei = json.load(f)

    r1_path = HISTORICAL_DIR / "elections" / "presidential_2022_r1_commune.parquet"
    r2_path = HISTORICAL_DIR / "elections" / "presidential_2022_r2_commune.parquet"
    if not r1_path.exists() or not r2_path.exists():
        logger.info("Commune R1/R2 parquet pair not present; keeping calibrated r2_transfers_ei.json.")
        return {"calibrated_from_communes": False, "n_communes": 0, "ei": base_ei}

    try:
        import pandas as pd

        df1 = pd.read_parquet(r1_path)
        df2 = pd.read_parquet(r2_path)
        if df1.empty or df2.empty:
            return {"calibrated_from_communes": False, "n_communes": 0, "ei": base_ei}

        blocs = list(cfg.bloc_ids)
        key_cols = ["dept_code", "commune_code"]
        if not all(k in df1.columns and k in df2.columns for k in key_cols):
            return {"calibrated_from_communes": False, "n_communes": 0, "ei": base_ei}

        merged = pd.merge(
            df1[[*key_cols, "inscrits", *[f"votes_{b}" for b in blocs]]],
            df2[[*key_cols, "inscrits", "votes_CEN", "votes_RN"]],
            on=key_cols,
            suffixes=("_r1", "_r2"),
        )
        if len(merged) < 200:
            return {"calibrated_from_communes": False, "n_communes": len(merged), "ei": base_ei}

        # Design matrix X = R1 shares of inscrits per bloc (N_communes x K)
        ins_r1 = np.maximum(merged["inscrits_r1"].to_numpy(dtype=float), 1.0)
        ins_r2 = np.maximum(merged["inscrits_r2"].to_numpy(dtype=float), 1.0)
        X = np.column_stack([
            merged[f"votes_{b}_r1" if f"votes_{b}_r1" in merged.columns else f"votes_{b}"].to_numpy(dtype=float) / ins_r1
            for b in blocs
        ])
        y_cen = np.clip(merged["votes_CEN_r2"].to_numpy(dtype=float) / ins_r2, 0.0, 1.0)
        y_rn = np.clip(merged["votes_RN_r2"].to_numpy(dtype=float) / ins_r2, 0.0, 1.0)

        # Ridge-augmented NNLS for numerical stability across collinear blocs
        lam = 15.0
        n_b = len(blocs)
        X_aug = np.vstack([X, lam * np.eye(n_b)])
        prior_anti = np.array([base_ei["duel_anti_rn"]["anti_rn_share_among_voters"][b] for b in blocs])
        prior_abst = np.array([base_ei["duel_anti_rn"]["abstention_rate_non_finalist"][b] for b in blocs])
        prior_to_cen = (1.0 - prior_abst) * prior_anti
        prior_to_rn = (1.0 - prior_abst) * (1.0 - prior_anti)

        coef_cen, _ = nnls(X_aug, np.concatenate([y_cen, lam * prior_to_cen]))
        coef_rn, _ = nnls(X_aug, np.concatenate([y_rn, lam * prior_to_rn]))

        # Clip each bloc's total active transfer <= 0.98
        tot = coef_cen + coef_rn
        over = tot > 0.98
        coef_cen[over] = coef_cen[over] / tot[over] * 0.98
        coef_rn[over] = coef_rn[over] / tot[over] * 0.98

        new_abst = {b: round(float(np.clip(1.0 - (coef_cen[i] + coef_rn[i]), 0.08, 0.65)), 3) for i, b in enumerate(blocs)}
        new_anti = {
            b: round(float(np.clip(coef_cen[i] / max(coef_cen[i] + coef_rn[i], 1e-4), 0.04, 0.96)), 3)
            for i, b in enumerate(blocs)
        }

        updated = dict(base_ei)
        updated["duel_anti_rn"]["abstention_rate_non_finalist"] = new_abst
        updated["duel_anti_rn"]["anti_rn_share_among_voters"] = new_anti
        updated["calibrated_n_communes"] = int(len(merged))
        with target_path.open("w", encoding="utf-8") as f:
            json.dump(updated, f, ensure_ascii=False, indent=2)

        logger.info("Calibrated EI R2 transfers from %d official communes.", len(merged))
        return {"calibrated_from_communes": True, "n_communes": int(len(merged)), "ei": updated}
    except Exception as exc:
        logger.warning("Commune EI calibration skipped (%s); using existing EI parameters.", exc)
        return {"calibrated_from_communes": False, "n_communes": 0, "ei": base_ei}
