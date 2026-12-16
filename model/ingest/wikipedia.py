"""Wikipedia polling table scraper for 2027 French Presidential & Legislative elections."""

from __future__ import annotations

import logging
import re
from io import StringIO
from typing import Any
import pandas as pd
import requests
from bs4 import BeautifulSoup

from model.config import ModelConfig, load_config
from model.ingest.schema import map_candidate_columns_to_blocs, validate_and_normalize_polls

logger = logging.getLogger(__name__)

WIKIPEDIA_URLS = {
    "presidential_r1": [
        "https://en.wikipedia.org/wiki/Opinion_polling_for_the_2027_French_presidential_election",
        "https://fr.wikipedia.org/wiki/Liste_de_sondages_sur_l%27%C3%A9lection_pr%C3%A9sidentielle_fran%C3%A7aise_de_2027",
    ],
    "legislative_r1": [
        "https://en.wikipedia.org/wiki/Next_French_legislative_election",
    ],
}

HEADERS = {
    "User-Agent": "ADFR-France-Electoral-Model/0.1 (https://github.com/example/adfr; educational research)"
}

_DATE_RANGE_RE = re.compile(
    r"(\d{1,2})\s*(?:[-–—]\s*(\d{1,2})\s+)?([A-Za-zéûôàç]+)\s+(\d{4})",
    re.IGNORECASE,
)

MONTH_MAP = {
    "jan": 1, "january": 1, "janvier": 1,
    "feb": 2, "february": 2, "février": 2, "fevrier": 2,
    "mar": 3, "march": 3, "mars": 3,
    "apr": 4, "april": 4, "avril": 4,
    "may": 5, "mai": 5,
    "jun": 6, "june": 6, "juin": 6,
    "jul": 7, "july": 7, "juillet": 7,
    "aug": 8, "august": 8, "août": 8, "aout": 8,
    "sep": 9, "sept": 9, "september": 9, "septembre": 9,
    "oct": 10, "october": 10, "octobre": 10,
    "nov": 11, "november": 11, "novembre": 11,
    "dec": 12, "december": 12, "décembre": 12, "decembre": 12,
}


def _parse_date_cell(val: Any) -> tuple[str | None, str | None]:
    text = re.sub(r"\[.*?\]", "", str(val)).strip()
    m = _DATE_RANGE_RE.search(text)
    if not m:
        dt = pd.to_datetime(text, errors="coerce")
        if pd.notna(dt):
            iso = dt.strftime("%Y-%m-%d")
            return iso, iso
        return None, None
    d1, d2, month_str, year_str = m.groups()
    month = MONTH_MAP.get(month_str.lower())
    if not month:
        return None, None
    year = int(year_str)
    end_day = int(d2) if d2 else int(d1)
    start_day = int(d1)
    try:
        start_iso = f"{year:04d}-{month:02d}-{start_day:02d}"
        end_iso = f"{year:04d}-{month:02d}-{end_day:02d}"
        pd.to_datetime(start_iso)
        pd.to_datetime(end_iso)
        return start_iso, end_iso
    except Exception:
        return None, None


def _clean_pct(val: Any) -> float:
    text = re.sub(r"\[.*?\]", "", str(val)).replace("%", "").replace(",", ".").strip()
    m = re.search(r"(\d+(?:\.\d+)?)", text)
    return float(m.group(1)) if m else 0.0


def _clean_sample(val: Any) -> int:
    text = re.sub(r"[^\d]", "", str(val))
    if not text:
        return 1000
    n = int(text)
    return n if n >= 200 else 1000


def _parse_html_tables(html: str, election: str, config: ModelConfig) -> pd.DataFrame:
    soup = BeautifulSoup(html, "lxml")
    tables = soup.find_all("table", class_="wikitable")
    rows_out: list[dict[str, Any]] = []

    for tbl in tables:
        try:
            parsed_list = pd.read_html(StringIO(str(tbl)))
            if not parsed_list:
                continue
            df = parsed_list[0]
        except Exception:
            continue

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [" ".join(str(c) for c in tup if "Unnamed" not in str(c)).strip() for tup in df.columns]
        else:
            df.columns = [str(c).strip() for c in df.columns]

        cols_lower = {c.lower(): c for c in df.columns}
        pollster_col = next((cols_lower[k] for k in cols_lower if "poll" in k or "institut" in k or "firm" in k or "source" in k), None)
        date_col = next((cols_lower[k] for k in cols_lower if "date" in k or "fieldwork" in k), None)
        sample_col = next((cols_lower[k] for k in cols_lower if "sample" in k or "échantillon" in k or "size" in k), None)

        if not pollster_col or not date_col:
            continue

        for _, r in df.iterrows():
            raw_pollster = re.sub(r"\[.*?\]", "", str(r[pollster_col])).strip()
            if not raw_pollster or raw_pollster.lower() in {"nan", "polling firm", "institut"}:
                continue
            s_date, e_date = _parse_date_cell(r[date_col])
            if not e_date:
                continue
            sample_size = _clean_sample(r[sample_col]) if sample_col else 1000

            rec: dict[str, Any] = {
                "election": election,
                "pollster": raw_pollster,
                "fieldwork_start": s_date or e_date,
                "fieldwork_end": e_date,
                "sample_size": sample_size,
                "methodology": "online",
                "source": "wikipedia",
            }
            for c in df.columns:
                if c in (pollster_col, date_col, sample_col):
                    continue
                rec[c] = _clean_pct(r[c])
            rows_out.append(rec)

    if not rows_out:
        return pd.DataFrame()
    raw_df = pd.DataFrame(rows_out)
    mapped = map_candidate_columns_to_blocs(raw_df, config)
    return validate_and_normalize_polls(mapped, config)


def fetch_wikipedia_polls(
    config: ModelConfig | None = None,
    timeout: int = 12,
) -> pd.DataFrame:
    """Fetch 2027 French Presidential and Legislative polls from Wikipedia.

    Returns an empty normalized DataFrame if offline or if parsing fails.
    """
    cfg = config or load_config()
    frames: list[pd.DataFrame] = []

    for election, urls in WIKIPEDIA_URLS.items():
        for url in urls:
            try:
                resp = requests.get(url, headers=HEADERS, timeout=timeout)
                resp.raise_for_status()
                parsed = _parse_html_tables(resp.text, election, cfg)
                if not parsed.empty:
                    logger.info("Scraped %d %s polls from %s", len(parsed), election, url)
                    frames.append(parsed)
                    break
            except Exception as exc:
                logger.warning("Could not fetch Wikipedia polls from %s: %s", url, exc)

    if not frames:
        return validate_and_normalize_polls(pd.DataFrame(), cfg)
    return validate_and_normalize_polls(pd.concat(frames, ignore_index=True), cfg)
