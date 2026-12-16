"""Schema validation, pollster normalization, and deduplication for French polls."""

from __future__ import annotations

import hashlib
from typing import Iterable
import numpy as np
import pandas as pd

from model.config import ModelConfig, load_config


VALID_ELECTIONS = ("presidential_r1", "presidential_r2", "legislative_r1")


def normalize_pollster_name(raw_name: str, config: ModelConfig) -> str:
    """Map raw pollster string (e.g. 'Ifop-Fiducial') to canonical pollster name."""
    cleaned = str(raw_name).strip()
    lowered = cleaned.lower()
    for canonical, meta in config.pollsters.items():
        aliases = [canonical] + list(meta.get("aliases", []))
        for alias in aliases:
            if lowered == alias.lower():
                return canonical
    for canonical, meta in config.pollsters.items():
        aliases = [canonical] + list(meta.get("aliases", []))
        for alias in aliases:
            if alias.lower() in lowered:
                return canonical
    return cleaned


def _compute_poll_id(row: pd.Series) -> str:
    if pd.notna(row.get("poll_id")) and str(row["poll_id"]).strip():
        return str(row["poll_id"]).strip()
    key = f"{row['election']}|{row['pollster']}|{row['fieldwork_start']}|{row['fieldwork_end']}|{int(row['sample_size'])}"
    return "poll_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def validate_and_normalize_polls(
    df: pd.DataFrame,
    config: ModelConfig | None = None,
) -> pd.DataFrame:
    """Validate, normalize, and deduplicate a polling DataFrame.

    - Normalizes pollster names via config aliases.
    - Parses fieldwork_start/end and computes mid_date.
    - Accepts bloc shares as either percentages (0-100) or proportions (0-1) and
      normalizes each row to sum strictly to 1.0 (with tiny epsilon floor for stability).
    - Deduplicates by (election, pollster, fieldwork_end, sample_size).
    """
    cfg = config or load_config()
    if df.empty:
        cols = [
            "poll_id",
            "election",
            "pollster",
            "fieldwork_start",
            "fieldwork_end",
            "mid_date",
            "sample_size",
            "methodology",
            "source",
            *cfg.bloc_ids,
        ]
        return pd.DataFrame(columns=cols)

    out = df.copy()
    required_base = {"election", "pollster", "fieldwork_end", "sample_size"}
    missing_base = required_base - set(out.columns)
    if missing_base:
        raise ValueError(f"Missing required poll columns: {sorted(missing_base)}")

    out["election"] = out["election"].astype(str).str.strip()
    out = out[out["election"].isin(VALID_ELECTIONS)].copy()
    if out.empty:
        return validate_and_normalize_polls(pd.DataFrame(), cfg)

    out["pollster"] = out["pollster"].apply(lambda x: normalize_pollster_name(x, cfg))

    if "fieldwork_start" not in out.columns:
        out["fieldwork_start"] = out["fieldwork_end"]
    out["fieldwork_start"] = pd.to_datetime(out["fieldwork_start"], errors="coerce").dt.strftime("%Y-%m-%d")
    out["fieldwork_end"] = pd.to_datetime(out["fieldwork_end"], errors="coerce").dt.strftime("%Y-%m-%d")
    out = out.dropna(subset=["fieldwork_end"]).copy()
    out["fieldwork_start"] = out["fieldwork_start"].fillna(out["fieldwork_end"])

    start_dt = pd.to_datetime(out["fieldwork_start"])
    end_dt = pd.to_datetime(out["fieldwork_end"])
    mid_dt = start_dt + (end_dt - start_dt) / 2
    out["mid_date"] = mid_dt.dt.strftime("%Y-%m-%d")

    out["sample_size"] = pd.to_numeric(out["sample_size"], errors="coerce").fillna(1000).astype(int)
    out = out[out["sample_size"] >= 200].copy()

    if "methodology" not in out.columns:
        out["methodology"] = "online"
    out["methodology"] = out["methodology"].fillna("online").astype(str)

    if "source" not in out.columns:
        out["source"] = "unknown"
    out["source"] = out["source"].fillna("unknown").astype(str)

    for bloc in cfg.bloc_ids:
        if bloc not in out.columns:
            out[bloc] = 0.0
        out[bloc] = pd.to_numeric(out[bloc], errors="coerce").fillna(0.0).clip(lower=0.0)

    # Detect percentages vs proportions row-wise
    bloc_matrix = out[list(cfg.bloc_ids)].to_numpy(dtype=float)
    row_sums = bloc_matrix.sum(axis=1)
    valid_mask = row_sums > 0.0
    out = out[valid_mask].copy()
    bloc_matrix = bloc_matrix[valid_mask]
    row_sums = row_sums[valid_mask]

    # Normalize every row to sum to 1.0, keeping positive floor 1e-4 for ALR/simplex stability
    normed = bloc_matrix / row_sums[:, None]
    normed = np.maximum(normed, 1e-4)
    normed = normed / normed.sum(axis=1, keepdims=True)
    for idx, bloc in enumerate(cfg.bloc_ids):
        out[bloc] = np.round(normed[:, idx], 6)

    if "poll_id" not in out.columns:
        out["poll_id"] = ""
    out["poll_id"] = out.apply(_compute_poll_id, axis=1)

    # Deduplicate overlapping polls (prefer manual > seed > wikipedia)
    source_priority = {"manual": 0, "manual_example": 1, "seed": 2, "wikipedia": 3}
    out["_prio"] = out["source"].map(lambda s: source_priority.get(s, 4))
    out = out.sort_values(["_prio", "mid_date", "pollster"]).drop_duplicates(
        subset=["election", "pollster", "fieldwork_end", "sample_size"], keep="first"
    )
    out = out.drop(columns=["_prio"]).sort_values(["election", "mid_date", "pollster"]).reset_index(drop=True)

    ordered_cols = [
        "poll_id",
        "election",
        "pollster",
        "fieldwork_start",
        "fieldwork_end",
        "mid_date",
        "sample_size",
        "methodology",
        "source",
        *cfg.bloc_ids,
    ]
    return out[ordered_cols]


def map_candidate_columns_to_blocs(
    raw_df: pd.DataFrame,
    config: ModelConfig | None = None,
) -> pd.DataFrame:
    """Aggregate raw candidate/party columns into canonical bloc columns using config aliases."""
    cfg = config or load_config()
    alias_lookup: dict[str, str] = {}
    for b in cfg.blocs:
        alias_lookup[b.id.lower()] = b.id
        for alias in b.aliases:
            alias_lookup[alias.lower()] = b.id

    out = pd.DataFrame(index=raw_df.index)
    for meta_col in ("poll_id", "election", "pollster", "fieldwork_start", "fieldwork_end", "sample_size", "methodology", "source"):
        if meta_col in raw_df.columns:
            out[meta_col] = raw_df[meta_col]

    for b_id in cfg.bloc_ids:
        out[b_id] = 0.0

    for col in raw_df.columns:
        col_str = str(col).strip()
        col_lower = col_str.lower()
        matched_bloc = alias_lookup.get(col_lower)
        if matched_bloc is None:
            for alias_l, b_id in alias_lookup.items():
                if len(alias_l) >= 4 and alias_l in col_lower:
                    matched_bloc = b_id
                    break
        if matched_bloc is not None:
            vals = pd.to_numeric(raw_df[col], errors="coerce").fillna(0.0).clip(lower=0.0)
            out[matched_bloc] = out[matched_bloc] + vals

    return out
