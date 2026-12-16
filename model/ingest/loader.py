"""Unified polling data loader combining live Wikipedia fetches, manual CSVs, and offline seed fallback."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from model.config import HISTORICAL_DIR, MANUAL_DIR, PROCESSED_DIR, REFERENCE_DIR, ModelConfig, load_config
from model.ingest.schema import validate_and_normalize_polls
from model.ingest.wikipedia import fetch_historical_final_polls, fetch_wikipedia_polls

logger = logging.getLogger(__name__)


def load_manual_polls(manual_dir: Path | None = None, config: ModelConfig | None = None) -> pd.DataFrame:
    """Load and normalize all CSV files inside data/manual/."""
    cfg = config or load_config()
    directory = manual_dir or MANUAL_DIR
    if not directory.exists():
        return validate_and_normalize_polls(pd.DataFrame(), cfg)

    frames: list[pd.DataFrame] = []
    for csv_path in sorted(directory.glob("*.csv")):
        if csv_path.name.startswith("crosstabs"):
            continue
        try:
            raw = pd.read_csv(csv_path)
            if "source" not in raw.columns:
                raw["source"] = f"manual:{csv_path.name}"
            frames.append(raw)
        except Exception as exc:
            logger.warning("Failed to read manual poll CSV %s: %s", csv_path, exc)

    if not frames:
        return validate_and_normalize_polls(pd.DataFrame(), cfg)
    return validate_and_normalize_polls(pd.concat(frames, ignore_index=True), cfg)


def load_all_polls(
    fetch_online: bool = False,
    save_processed: bool = True,
    config: ModelConfig | None = None,
    min_date: str = "2024-07-01",
    min_real_polls_to_drop_seed: int = 8,
) -> pd.DataFrame:
    """Load, merge, validate, and deduplicate all 2027-cycle polling sources.

    Uses live Wikipedia + manual CSV polls exclusively for any election that has
    >= `min_real_polls_to_drop_seed` real polls, keeping `seed_polls_2027.csv`
    strictly as an offline fallback when live polls are unavailable.
    """
    cfg = config or load_config()
    real_frames: list[pd.DataFrame] = []

    manual_df = load_manual_polls(MANUAL_DIR, cfg)
    if not manual_df.empty:
        real_frames.append(manual_df)

    live_cache_path = PROCESSED_DIR / "live_wikipedia_polls.csv"
    wiki_df = pd.DataFrame()
    if fetch_online:
        wiki_df = fetch_wikipedia_polls(cfg)
        if not wiki_df.empty and save_processed:
            PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
            wiki_df.to_csv(live_cache_path, index=False)
    elif live_cache_path.exists():
        try:
            wiki_df = validate_and_normalize_polls(pd.read_csv(live_cache_path), cfg)
        except Exception as exc:
            logger.warning("Could not read cached live Wikipedia polls (%s).", exc)

    if not wiki_df.empty:
        real_frames.append(wiki_df)

    real_combined = (
        validate_and_normalize_polls(pd.concat(real_frames, ignore_index=True), cfg)
        if real_frames
        else validate_and_normalize_polls(pd.DataFrame(), cfg)
    )
    if not real_combined.empty:
        if "cycle" in real_combined.columns:
            real_combined = real_combined[real_combined["cycle"] == cfg.cycle].copy()
        if min_date:
            real_combined = real_combined[real_combined["mid_date"] >= min_date].copy()

    # Check election-by-election whether seed fallback is needed
    seed_path = REFERENCE_DIR / "seed_polls_2027.csv"
    seed_df = pd.DataFrame()
    if seed_path.exists():
        raw_seed = pd.read_csv(seed_path)
        if "source" not in raw_seed.columns:
            raw_seed["source"] = "seed"
        seed_df = validate_and_normalize_polls(raw_seed, cfg)

    final_frames: list[pd.DataFrame] = []
    for election in ("presidential_r1", "presidential_r2", "legislative_r1"):
        real_sub = real_combined[real_combined["election"] == election] if not real_combined.empty else pd.DataFrame()
        # Drop synthetic manual_example template rows when genuine live/manual polls >= threshold
        genuine_sub = real_sub[real_sub["source"] != "manual_example"] if not real_sub.empty else pd.DataFrame()
        if len(genuine_sub) >= min_real_polls_to_drop_seed:
            final_frames.append(genuine_sub)
        else:
            if not real_sub.empty:
                final_frames.append(real_sub)
            if not seed_df.empty:
                seed_sub = seed_df[seed_df["election"] == election]
                if not seed_sub.empty:
                    final_frames.append(seed_sub)

    combined = (
        validate_and_normalize_polls(pd.concat(final_frames, ignore_index=True), cfg)
        if final_frames
        else validate_and_normalize_polls(pd.DataFrame(), cfg)
    )

    if save_processed:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        for election in ("presidential_r1", "presidential_r2", "legislative_r1"):
            sub = combined[combined["election"] == election]
            sub.to_csv(PROCESSED_DIR / f"{election}_polls.csv", index=False)
        combined.to_csv(PROCESSED_DIR / "all_polls.csv", index=False)

    return combined


def load_historical_polls(
    fetch_online: bool = False,
    save_historical: bool = True,
    cycles: tuple[int, ...] = (2017, 2022, 2024),
    window_days: int = 14,
    config: ModelConfig | None = None,
) -> pd.DataFrame:
    """Load or scrape historical final polls (2017/2022 Presidential + 2024 Legislative)."""
    cfg = config or load_config()
    hist_csv = HISTORICAL_DIR / "polls" / "historical_final_polls.csv"

    if not fetch_online:
        if hist_csv.exists():
            return validate_and_normalize_polls(pd.read_csv(hist_csv), cfg)
        return validate_and_normalize_polls(pd.DataFrame(), cfg)

    out_path = hist_csv if save_historical else None
    return fetch_historical_final_polls(
        cycles=cycles,
        window_days=window_days,
        config=cfg,
        output_path=out_path,
    )
