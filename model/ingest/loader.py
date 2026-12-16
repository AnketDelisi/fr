"""Unified polling data loader combining seed history, optional live Wikipedia fetch, and manual CSVs."""

from __future__ import annotations

import logging
from pathlib import Path
import pandas as pd

from model.config import MANUAL_DIR, PROCESSED_DIR, REFERENCE_DIR, ModelConfig, load_config
from model.ingest.schema import validate_and_normalize_polls
from model.ingest.wikipedia import fetch_wikipedia_polls

logger = logging.getLogger(__name__)


def load_manual_polls(manual_dir: Path | None = None, config: ModelConfig | None = None) -> pd.DataFrame:
    """Load and normalize all CSV files inside data/manual/."""
    cfg = config or load_config()
    directory = manual_dir or MANUAL_DIR
    if not directory.exists():
        return validate_and_normalize_polls(pd.DataFrame(), cfg)

    frames: list[pd.DataFrame] = []
    for csv_path in sorted(directory.glob("*.csv")):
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
) -> pd.DataFrame:
    """Load, merge, validate, and deduplicate all polling sources."""
    cfg = config or load_config()
    frames: list[pd.DataFrame] = []

    seed_path = REFERENCE_DIR / "seed_polls_2027.csv"
    if seed_path.exists():
        seed_df = pd.read_csv(seed_path)
        if "source" not in seed_df.columns:
            seed_df["source"] = "seed"
        frames.append(seed_df)

    manual_df = load_manual_polls(MANUAL_DIR, cfg)
    if not manual_df.empty:
        frames.append(manual_df)

    if fetch_online:
        wiki_df = fetch_wikipedia_polls(cfg)
        if not wiki_df.empty:
            frames.append(wiki_df)

    if not frames:
        combined = validate_and_normalize_polls(pd.DataFrame(), cfg)
    else:
        combined = validate_and_normalize_polls(pd.concat(frames, ignore_index=True), cfg)

    if save_processed:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        for election in ("presidential_r1", "legislative_r1"):
            sub = combined[combined["election"] == election]
            sub.to_csv(PROCESSED_DIR / f"{election}_polls.csv", index=False)
        combined.to_csv(PROCESSED_DIR / "all_polls.csv", index=False)

    return combined
