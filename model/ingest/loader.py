"""Unified polling data loader combining live Wikipedia fetches, manual CSVs, and offline seed fallback."""

from __future__ import annotations

import logging
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd

from model.config import HISTORICAL_DIR, MANUAL_DIR, PROCESSED_DIR, REFERENCE_DIR, ModelConfig, load_config
from model.ingest.schema import validate_and_normalize_polls
from model.ingest.wikipedia import fetch_historical_final_polls, fetch_wikipedia_polls

logger = logging.getLogger(__name__)


def _paris_tz() -> ZoneInfo | timezone:
    try:
        return ZoneInfo("Europe/Paris")
    except ZoneInfoNotFoundError:
        # Fallback CEST (+02:00) for spring/summer French elections when tzdata isn't installed
        return timezone(timedelta(hours=2))


def apply_legal_blackout_cutoff(
    df: pd.DataFrame,
    election_dates: dict[str, str] | None = None,
    config: ModelConfig | None = None,
) -> tuple[pd.DataFrame, int]:
    """Enforce French 1977 Polling Act blackout: Friday 23:59 Europe/Paris before each election Sunday.

    Drops any poll whose fieldwork_end falls after the legal cutoff on the Friday immediately
    preceding its corresponding election Sunday (and on/before election day + 1).
    Returns (filtered_df, n_blackout_filtered).
    """
    if df.empty or "fieldwork_end" not in df.columns or "election" not in df.columns:
        out = df.copy()
        out.attrs["n_blackout_filtered"] = 0
        return out, 0

    cfg = config or load_config()
    dates_map = election_dates or {
        "presidential_r1": cfg.presidential_r1_date,
        "presidential_r2": cfg.presidential_r2_date,
        "legislative_r1": cfg.legislative_r1_date,
        "legislative_r2": cfg.legislative_r2_date,
    }
    paris = _paris_tz()
    keep = pd.Series(True, index=df.index)

    for elec, date_str in dates_map.items():
        if not date_str:
            continue
        elec_date = datetime.strptime(date_str[:10], "%Y-%m-%d").date()
        # Most recent Friday strictly before election Sunday (Sunday->Friday is -2 days)
        days_back = (elec_date.weekday() - 4) % 7
        if days_back == 0:
            days_back = 7
        friday_date = elec_date - timedelta(days=days_back)
        cutoff_dt = datetime.combine(friday_date, time(23, 59, 59), tzinfo=paris)

        sub_mask = df["election"] == elec
        if not sub_mask.any():
            continue

        fw_end = pd.to_datetime(df.loc[sub_mask, "fieldwork_end"], errors="coerce")
        for idx, dt_val in fw_end.items():
            if pd.isna(dt_val):
                continue
            poll_end = datetime.combine(dt_val.date(), time(12, 0, 0), tzinfo=paris)
            # Only enforce blackout on polls within the active election cycle (ignore unrelated future polls)
            if poll_end.date() > cutoff_dt.date() and poll_end.date() <= elec_date + timedelta(days=2):
                keep.loc[idx] = False

    n_filtered = int((~keep).sum())
    filtered = df[keep].reset_index(drop=True)
    filtered.attrs["n_blackout_filtered"] = n_filtered
    if n_filtered > 0:
        logger.info("Legal blackout guard (Fri 23:59 Europe/Paris) filtered %d poll(s).", n_filtered)
    return filtered, n_filtered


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
    combined, n_blackout_filtered = apply_legal_blackout_cutoff(combined, config=cfg)

    if save_processed:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        for election in ("presidential_r1", "presidential_r2", "legislative_r1"):
            sub = combined[combined["election"] == election]
            sub.to_csv(PROCESSED_DIR / f"{election}_polls.csv", index=False)
        combined.to_csv(PROCESSED_DIR / "all_polls.csv", index=False)

    combined.attrs["n_blackout_filtered"] = n_blackout_filtered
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
