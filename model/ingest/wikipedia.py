"""Wikipedia polling table scrapers for 2027 (FR + EN, R1 scenarios + R2 matchups) and 2017/2022/2024 historical calibration."""

from __future__ import annotations

import json
import logging
import re
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup, Tag

from model.config import HISTORICAL_DIR, REFERENCE_DIR, ModelConfig, load_config
from model.ingest.http import create_session, fetch_text
from model.ingest.schema import (
    infer_scenario_id,
    normalize_candidate_name,
    resolve_candidate_bloc,
    strip_accents_lower,
    validate_and_normalize_polls,
)

logger = logging.getLogger(__name__)

# Live 2027 polling URLs (both EN and FR)
WIKIPEDIA_URLS_2027: dict[str, list[tuple[str, str]]] = {
    "presidential": [
        ("wikipedia_en", "https://en.wikipedia.org/wiki/Opinion_polling_for_the_2027_French_presidential_election"),
        ("wikipedia_fr", "https://fr.wikipedia.org/wiki/Liste_de_sondages_sur_l%27%C3%A9lection_pr%C3%A9sidentielle_fran%C3%A7aise_de_2027"),
    ],
    "legislative_r1": [
        ("wikipedia_en", "https://en.wikipedia.org/wiki/Next_French_legislative_election"),
        ("wikipedia_fr", "https://fr.wikipedia.org/wiki/Liste_de_sondages_sur_les_prochaines_%C3%A9lections_l%C3%A9gislatives_fran%C3%A7aises"),
    ],
}

# Backward-compatible constant preserved for callers/tests
WIKIPEDIA_URLS: dict[str, list[str]] = {
    "presidential_r1": [u for _, u in WIKIPEDIA_URLS_2027["presidential"]],
    "legislative_r1": [u for _, u in WIKIPEDIA_URLS_2027["legislative_r1"]],
}

# Historical election polling URLs (2017, 2022, 2024) for empirical house-effect calibration
HISTORICAL_WIKIPEDIA_URLS: dict[tuple[int, str], list[tuple[str, str]]] = {
    (2017, "presidential"): [
        ("wikipedia_en", "https://en.wikipedia.org/wiki/Opinion_polling_for_the_2017_French_presidential_election"),
        ("wikipedia_fr", "https://fr.wikipedia.org/wiki/Liste_de_sondages_sur_l%27%C3%A9lection_pr%C3%A9sidentielle_fran%C3%A7aise_de_2017"),
    ],
    (2022, "presidential"): [
        ("wikipedia_en", "https://en.wikipedia.org/wiki/Opinion_polling_for_the_2022_French_presidential_election"),
        ("wikipedia_fr", "https://fr.wikipedia.org/wiki/Liste_de_sondages_sur_l%27%C3%A9lection_pr%C3%A9sidentielle_fran%C3%A7aise_de_2022"),
    ],
    (2024, "legislative_r1"): [
        ("wikipedia_en", "https://en.wikipedia.org/wiki/Opinion_polling_for_the_2024_French_legislative_election"),
        ("wikipedia_fr", "https://fr.wikipedia.org/wiki/Liste_de_sondages_sur_les_%C3%A9lections_l%C3%A9gislatives_fran%C3%A7aises_de_2024"),
    ],
}

HISTORICAL_ELECTION_DATES: dict[tuple[int, str], str] = {
    (2017, "presidential"): "2017-04-23",
    (2022, "presidential"): "2022-04-10",
    (2024, "legislative_r1"): "2024-06-30",
}

MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1, "janvier": 1, "janv": 1,
    "feb": 2, "february": 2, "fevrier": 2, "fev": 2,
    "mar": 3, "march": 3, "mars": 3,
    "apr": 4, "april": 4, "avril": 4, "avr": 4,
    "may": 5, "mai": 5,
    "jun": 6, "june": 6, "juin": 6,
    "jul": 7, "july": 7, "juillet": 7, "juil": 7,
    "aug": 8, "august": 8, "aout": 8,
    "sep": 9, "sept": 9, "september": 9, "septembre": 9,
    "oct": 10, "october": 10, "octobre": 10,
    "nov": 11, "november": 11, "novembre": 11,
    "dec": 12, "december": 12, "decembre": 12,
}

_CROSS_YEAR_RE = re.compile(
    r"(\d{1,2})(?:er|st|nd|rd|th)?\s+([A-Za-zÀ-ÿ.]+)\s+(\d{4})\s*(?:[-–—]|au|to)\s*"
    r"(\d{1,2})(?:er|st|nd|rd|th)?\s+([A-Za-zÀ-ÿ.]+)\s+(\d{4})",
    re.IGNORECASE,
)
_CROSS_MONTH_RE = re.compile(
    r"(\d{1,2})(?:er|st|nd|rd|th)?\s+([A-Za-zÀ-ÿ.]+)\s*(?:[-–—]|au|to)\s*"
    r"(\d{1,2})(?:er|st|nd|rd|th)?\s+([A-Za-zÀ-ÿ.]+)(?:\s+(\d{4}))?",
    re.IGNORECASE,
)
_SAME_MONTH_RE = re.compile(
    r"(\d{1,2})(?:er|st|nd|rd|th)?\s*(?:(?:[-–—]|au|to)\s*(\d{1,2})(?:er|st|nd|rd|th)?\s+)?([A-Za-zÀ-ÿ.]+)(?:\s+(\d{4}))?",
    re.IGNORECASE,
)

_NON_CANDIDATE_TOKENS = (
    "poll", "institut", "firm", "source", "commanditaire", "client", "sponsor",
    "date", "fieldwork", "sample", "echantillon", "size", "lead", "ecart", "margin",
    "abstention", "undecided", "nsp", "blanc", "nul", "turnout", "participation",
    "method", "mode", "type", "others", "autres", "notes", "area",
)

_SKIP_POLLSTER_KEYWORDS = (
    "election", "result", "resultat", "moyenne", "average", "1st round",
    "2nd round", "1er tour", "2e tour", "2eme tour", "actual", "official",
)


def _lookup_month(token: str) -> int | None:
    cleaned = strip_accents_lower(token).rstrip(".")
    return MONTH_MAP.get(cleaned)


def _parse_date_cell(val: Any, default_year: int | None = None) -> tuple[str | None, str | None]:
    text = re.sub(r"\[[^\]]*\]", "", str(val or "")).strip()
    text = re.sub(r"^\s*du\s+", "", text, flags=re.IGNORECASE)
    if not text or text.lower() in {"nan", "none", ""}:
        return None, None

    # 1. Cross-year range: "28 Dec 2025 - 2 Jan 2026"
    m = _CROSS_YEAR_RE.search(text)
    if m:
        d1, m1_s, y1_s, d2, m2_s, y2_s = m.groups()
        m1, m2 = _lookup_month(m1_s), _lookup_month(m2_s)
        if m1 and m2:
            try:
                s_iso = f"{int(y1_s):04d}-{m1:02d}-{int(d1):02d}"
                e_iso = f"{int(y2_s):04d}-{m2:02d}-{int(d2):02d}"
                pd.to_datetime(s_iso)
                pd.to_datetime(e_iso)
                return s_iso, e_iso
            except Exception:
                pass

    # 2. Cross-month range: "30 Nov - 2 Dec 2026" or "30 novembre au 2 décembre 2026"
    m = _CROSS_MONTH_RE.search(text)
    if m:
        d1, m1_s, d2, m2_s, y_s = m.groups()
        m1, m2 = _lookup_month(m1_s), _lookup_month(m2_s)
        year = int(y_s) if y_s else default_year
        if m1 and m2 and year:
            try:
                y1 = year - 1 if m1 > m2 else year
                s_iso = f"{y1:04d}-{m1:02d}-{int(d1):02d}"
                e_iso = f"{year:04d}-{m2:02d}-{int(d2):02d}"
                pd.to_datetime(s_iso)
                pd.to_datetime(e_iso)
                return s_iso, e_iso
            except Exception:
                pass

    # 3. Same-month range or single date: "15-17 Nov 2026" / "1er avril 2022"
    m = _SAME_MONTH_RE.search(text)
    if m:
        d1, d2, m_s, y_s = m.groups()
        month = _lookup_month(m_s)
        year = int(y_s) if y_s else default_year
        if month and year:
            try:
                s_day = int(d1)
                e_day = int(d2) if d2 else s_day
                s_iso = f"{year:04d}-{month:02d}-{s_day:02d}"
                e_iso = f"{year:04d}-{month:02d}-{e_day:02d}"
                pd.to_datetime(s_iso)
                pd.to_datetime(e_iso)
                return s_iso, e_iso
            except Exception:
                pass

    # 4. ISO or standard pandas fallback
    dt = pd.to_datetime(text, errors="coerce")
    if pd.notna(dt):
        iso = dt.strftime("%Y-%m-%d")
        return iso, iso
    return None, None


def _clean_pct(val: Any) -> float:
    text = re.sub(r"\[[^\]]*\]", "", str(val or "")).replace("%", "").replace(",", ".").strip()
    if not text or text in {"-", "–", "—", "N/A", "n/a", "?"}:
        return 0.0
    m = re.search(r"(\d+(?:\.\d+)?)", text)
    if not m:
        return 0.0
    v = float(m.group(1))
    return v if 0.0 <= v <= 100.0 else 0.0


def _clean_sample(val: Any) -> int:
    text = re.sub(r"\[[^\]]*\]", "", str(val or ""))
    text = re.sub(r"[^\d]", "", text)
    if not text:
        return 1000
    n = int(text)
    return n if n >= 200 else 1000


def _detect_mode(*texts: Any) -> str:
    joined = strip_accents_lower(" ".join(str(t or "") for t in texts))
    if any(k in joined for k in ("cati", "telephone", "phone", "tel.")):
        return "cati"
    if any(k in joined for k in ("likely", "certains", "surs")):
        return "likely_voter"
    return "online"


def _extract_table_context(tbl: Tag) -> tuple[str, int | None]:
    """Read preceding h2/h3/h4 headings and caption for section context & year."""
    parts: list[str] = []
    cap = tbl.find("caption")
    if cap:
        parts.append(cap.get_text(" ", strip=True))
    for heading in tbl.find_all_previous(["h2", "h3", "h4"], limit=3):
        parts.append(heading.get_text(" ", strip=True))
    ctx = " | ".join(parts)
    m_year = re.search(r"\b(201\d|202\d)\b", ctx)
    year = int(m_year.group(1)) if m_year else None
    return ctx, year


def _is_non_candidate_col(col_name: str) -> bool:
    low = strip_accents_lower(col_name)
    if not low or low.startswith("unnamed"):
        return True
    return any(tok in low for tok in _NON_CANDIDATE_TOKENS)


def _classify_table_cols(columns: list[str]) -> tuple[str | None, str | None, str | None, str | None]:
    pollster_col = None
    date_col = None
    sample_col = None
    mode_col = None
    for c in columns:
        low = strip_accents_lower(c)
        if pollster_col is None and any(k in low for k in ("poll", "institut", "sondeur", "firm", "source")):
            pollster_col = c
        elif date_col is None and any(k in low for k in ("date", "fieldwork")):
            date_col = c
        elif sample_col is None and any(k in low for k in ("sample", "echantillon", "size")):
            sample_col = c
        elif mode_col is None and any(k in low for k in ("method", "mode", "type")):
            mode_col = c
    return pollster_col, date_col, sample_col, mode_col


def _is_r2_context(ctx: str, candidate_cols: list[str], election_family: str) -> bool:
    if election_family != "presidential":
        return False
    ctx_low = strip_accents_lower(ctx)
    if any(k in ctx_low for k in ("second round", "2nd round", "deuxieme tour", "second tour", "2e tour", "runoff", "head-to-head", "duels")):
        return True
    # Also detect explicit "A vs B" columns or 2-candidate tables
    if len(candidate_cols) == 2:
        blocs = [resolve_candidate_bloc(c) for c in candidate_cols]
        if all(blocs) and blocs[0] != blocs[1]:
            return True
    return False


def _extract_r2_pairs(df: pd.DataFrame, candidate_cols: list[str], config: ModelConfig) -> list[tuple[str, str]]:
    """Pair candidate columns for R2 tables (handles MultiIndex top-level grouping or adjacent 2-col pairs)."""
    if isinstance(df.columns, pd.MultiIndex):
        # Group by top-level label if two candidate subcolumns share the same top-level header
        groups: dict[str, list[str]] = {}
        for tup in df.columns:
            flat = " ".join(str(x) for x in tup if "Unnamed" not in str(x)).strip()
            if flat not in candidate_cols:
                continue
            top = str(tup[0]).strip()
            groups.setdefault(top, []).append(flat)
        pairs = [(cols[0], cols[1]) for cols in groups.values() if len(cols) == 2]
        if pairs:
            return pairs

    if len(candidate_cols) == 2:
        return [(candidate_cols[0], candidate_cols[1])]

    # Fallback for flat multi-duel headers where adjacent candidate pairs share ~100% sum
    pairs_out: list[tuple[str, str]] = []
    if len(candidate_cols) >= 4 and len(candidate_cols) % 2 == 0:
        for i in range(0, len(candidate_cols), 2):
            c_a, c_b = candidate_cols[i], candidate_cols[i + 1]
            ba = resolve_candidate_bloc(c_a, config)
            bb = resolve_candidate_bloc(c_b, config)
            if ba and bb and ba != bb:
                pairs_out.append((c_a, c_b))
    return pairs_out


def _parse_html_tables(
    html: str,
    election_family: str,
    config: ModelConfig,
    source_tag: str = "wikipedia",
    cycle: int | None = None,
    include_r2: bool = True,
) -> pd.DataFrame:
    """Parse all wikitable poll tables from an EN or FR Wikipedia page HTML string."""
    soup = BeautifulSoup(html, "lxml")
    tables = soup.find_all("table", class_="wikitable")
    r1_rows: list[dict[str, Any]] = []
    r2_rows: list[dict[str, Any]] = []
    target_cycle = cycle or config.cycle

    for tbl in tables:
        ctx, ctx_year = _extract_table_context(tbl)
        default_year = ctx_year or (target_cycle - 1 if target_cycle == 2027 else target_cycle)
        try:
            if source_tag.endswith("_fr") or "fr.wikipedia.org" in source_tag:
                parsed_list = pd.read_html(StringIO(str(tbl)), decimal=",", thousands="\xa0")
            else:
                parsed_list = pd.read_html(StringIO(str(tbl)))
            if not parsed_list:
                continue
            df = parsed_list[0]
        except Exception:
            continue

        orig_columns = df.columns
        if isinstance(orig_columns, pd.MultiIndex):
            flat_cols = [
                " ".join(str(c) for c in tup if "Unnamed" not in str(c)).strip()
                for tup in orig_columns
            ]
        else:
            flat_cols = [str(c).strip() for c in orig_columns]

        # Make duplicate column names unique cleanly while preserving MultiIndex structure if needed
        df_flat = df.copy()
        df_flat.columns = flat_cols
        pollster_col, date_col, sample_col, mode_col = _classify_table_cols(flat_cols)
        if not pollster_col or not date_col:
            continue

        candidate_cols = [
            c for c in flat_cols
            if c not in (pollster_col, date_col, sample_col, mode_col)
            and not _is_non_candidate_col(c)
            and resolve_candidate_bloc(c, config) is not None
        ]
        if not candidate_cols:
            continue

        is_r2 = _is_r2_context(ctx, candidate_cols, election_family)
        if is_r2 and not include_r2:
            continue

        r2_pairs = _extract_r2_pairs(df, candidate_cols, config) if is_r2 else []

        for row_pos in range(len(df_flat)):
            row_series = df_flat.iloc[row_pos]
            raw_pollster = re.sub(r"\[[^\]]*\]", "", str(row_series[pollster_col])).strip()
            p_low = strip_accents_lower(raw_pollster)
            if not raw_pollster or p_low in {"nan", "polling firm", "institut", "sondeur"}:
                continue
            if any(k in p_low for k in _SKIP_POLLSTER_KEYWORDS):
                continue

            s_date, e_date = _parse_date_cell(row_series[date_col], default_year=default_year)
            if not e_date:
                continue
            sample_size = _clean_sample(row_series[sample_col]) if sample_col else 1000
            mode_val = _detect_mode(
                raw_pollster,
                row_series[sample_col] if sample_col else "",
                row_series[mode_col] if mode_col else "",
            )

            if is_r2 and r2_pairs:
                for col_a, col_b in r2_pairs:
                    # Extract values by matching flat col name positionally
                    sa = _clean_pct(row_series[col_a].iloc[0] if isinstance(row_series[col_a], pd.Series) else row_series[col_a])
                    sb = _clean_pct(row_series[col_b].iloc[0] if isinstance(row_series[col_b], pd.Series) else row_series[col_b])
                    if sa <= 0 or sb <= 0:
                        continue
                    # Strip any top-level MultiIndex prefix like "Le Pen vs Philippe Le Pen"
                    cand_a_raw = col_a.split(" vs ")[-1] if " vs " in col_a else col_a
                    cand_b_raw = col_b.split(" vs ")[-1] if " vs " in col_b else col_b
                    cand_a = normalize_candidate_name(cand_a_raw)
                    cand_b = normalize_candidate_name(cand_b_raw)
                    bloc_a = resolve_candidate_bloc(cand_a, config) or resolve_candidate_bloc(col_a, config) or ""
                    bloc_b = resolve_candidate_bloc(cand_b, config) or resolve_candidate_bloc(col_b, config) or ""
                    if not bloc_a or not bloc_b or bloc_a == bloc_b:
                        continue
                    r2_rows.append(
                        {
                            "cycle": target_cycle,
                            "election": "presidential_r2",
                            "pollster": raw_pollster,
                            "fieldwork_start": s_date or e_date,
                            "fieldwork_end": e_date,
                            "sample_size": sample_size,
                            "methodology": mode_val,
                            "mode": mode_val,
                            "source": source_tag,
                            "candidate_a": cand_a,
                            "candidate_b": cand_b,
                            "bloc_a": bloc_a,
                            "bloc_b": bloc_b,
                            "share_a": sa,
                            "share_b": sb,
                        }
                    )
                continue

            # R1 parsing: aggregate candidate columns into canonical 8 blocs + scenario metadata
            elec_name = "presidential_r1" if election_family == "presidential" else "legislative_r1"
            bloc_totals: dict[str, float] = {b: 0.0 for b in config.bloc_ids}
            active_candidates: list[str] = []
            cand_share_raw: dict[str, float] = {}
            for c_col in candidate_cols:
                raw_val = row_series[c_col]
                val = _clean_pct(raw_val.iloc[0] if isinstance(raw_val, pd.Series) else raw_val)
                if val <= 0.0:
                    continue
                bloc = resolve_candidate_bloc(c_col, config)
                if bloc is None:
                    continue
                bloc_totals[bloc] += val
                cname = normalize_candidate_name(c_col)
                if cname:
                    cand_share_raw[cname] = cand_share_raw.get(cname, 0.0) + val
                    if cname not in active_candidates:
                        active_candidates.append(cname)

            tot_b = sum(bloc_totals.values())
            if tot_b < 40.0:
                continue

            tot_c = sum(cand_share_raw.values())
            norm_cand_shares = (
                {k: round(v / tot_c, 5) for k, v in cand_share_raw.items()}
                if tot_c > 0
                else {}
            )
            scenario = infer_scenario_id(active_candidates, context=ctx) if elec_name == "presidential_r1" else "baseline"
            rec: dict[str, Any] = {
                "cycle": target_cycle,
                "election": elec_name,
                "pollster": raw_pollster,
                "fieldwork_start": s_date or e_date,
                "fieldwork_end": e_date,
                "sample_size": sample_size,
                "methodology": mode_val,
                "mode": mode_val,
                "scenario": scenario,
                "candidates": "|".join(active_candidates),
                "candidate_shares": json.dumps(norm_cand_shares, ensure_ascii=False),
                "source": source_tag,
                **bloc_totals,
            }
            r1_rows.append(rec)

    frames: list[pd.DataFrame] = []
    if r1_rows:
        frames.append(validate_and_normalize_polls(pd.DataFrame(r1_rows), config))
    if r2_rows:
        frames.append(validate_and_normalize_polls(pd.DataFrame(r2_rows), config))
    if not frames:
        return validate_and_normalize_polls(pd.DataFrame(), config)
    return validate_and_normalize_polls(pd.concat(frames, ignore_index=True), config)


def fetch_wikipedia_polls(
    config: ModelConfig | None = None,
    timeout: int = 12,
    include_r2: bool = True,
) -> pd.DataFrame:
    """Fetch live 2027 French Presidential (R1 scenarios + R2 matchups) and Legislative polls from FR + EN Wikipedia."""
    cfg = config or load_config()
    frames: list[pd.DataFrame] = []
    session = create_session()
    try:
        for election_family, url_entries in WIKIPEDIA_URLS_2027.items():
            for source_tag, url in url_entries:
                try:
                    html = fetch_text(url, timeout=timeout, session=session)
                    parsed = _parse_html_tables(
                        html,
                        election_family=election_family,
                        config=cfg,
                        source_tag=source_tag,
                        cycle=cfg.cycle,
                        include_r2=include_r2,
                    )
                    if not parsed.empty:
                        logger.info("Scraped %d %s polls from %s", len(parsed), election_family, url)
                        frames.append(parsed)
                except Exception as exc:
                    logger.warning("Could not fetch Wikipedia polls from %s: %s", url, exc)
    finally:
        session.close()

    if not frames:
        return validate_and_normalize_polls(pd.DataFrame(), cfg)
    return validate_and_normalize_polls(pd.concat(frames, ignore_index=True), cfg)


def fetch_historical_final_polls(
    cycles: tuple[int, ...] = (2017, 2022, 2024),
    window_days: int = 14,
    config: ModelConfig | None = None,
    timeout: int = 15,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Scrape 2017/2022 Presidential and 2024 Legislative final polls (last `window_days` before R1)."""
    cfg = config or load_config()
    frames: list[pd.DataFrame] = []
    session = create_session()
    try:
        for (cycle, elec_family), url_entries in HISTORICAL_WIKIPEDIA_URLS.items():
            if cycle not in cycles:
                continue
            r1_dt = pd.to_datetime(HISTORICAL_ELECTION_DATES[(cycle, elec_family)])
            min_dt = r1_dt - pd.Timedelta(days=window_days)

            for source_tag, url in url_entries:
                try:
                    html = fetch_text(url, timeout=timeout, session=session)
                    fam = "presidential" if elec_family == "presidential" else "legislative"
                    parsed = _parse_html_tables(
                        html,
                        election_family=fam,
                        config=cfg,
                        source_tag=source_tag,
                        cycle=cycle,
                        include_r2=False,
                    )
                    if parsed.empty:
                        continue
                    end_dts = pd.to_datetime(parsed["fieldwork_end"])
                    final_win = parsed[(end_dts >= min_dt) & (end_dts <= r1_dt)].copy()
                    if not final_win.empty:
                        frames.append(final_win)
                except Exception as exc:
                    logger.warning("Could not fetch historical polls (%s %s) from %s: %s", cycle, elec_family, url, exc)
    finally:
        session.close()

    if not frames:
        out = validate_and_normalize_polls(pd.DataFrame(), cfg)
    else:
        out = validate_and_normalize_polls(pd.concat(frames, ignore_index=True), cfg)

    if output_path is not None and not out.empty:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(output_path, index=False)
    return out


def compute_empirical_house_priors(
    polls_df: pd.DataFrame,
    official_results_by_cycle: dict[int, dict[str, float]],
    config: ModelConfig | None = None,
    prior_sd_alr: float = 0.10,
) -> dict[str, Any]:
    """Compute empirical centered ALR pollster house effects from historical final polls vs official results."""
    cfg = config or load_config()
    blocs = list(cfg.bloc_ids)
    ref_bloc = cfg.reference_bloc
    non_ref_blocs = [b for b in blocs if b != ref_bloc]

    if polls_df.empty or not official_results_by_cycle:
        return {
            "description": "Empirical pollster bias priors (ALR-scale offset relative to official results)",
            "prior_sd_alr": prior_sd_alr,
            "pollsters": {},
        }

    def _to_alr(shares_map: dict[str, float]) -> np.ndarray:
        vec = np.array([max(float(shares_map.get(b, 0.0)), 1e-4) for b in blocs], dtype=float)
        vec /= vec.sum()
        ref_val = vec[blocs.index(ref_bloc)]
        return np.array([np.log(vec[blocs.index(b)] / ref_val) for b in non_ref_blocs], dtype=float)

    pollster_errors: dict[str, list[np.ndarray]] = {}
    for _, row in polls_df.iterrows():
        cyc = int(row.get("cycle", cfg.cycle))
        if cyc not in official_results_by_cycle:
            continue
        actual_alr = _to_alr(official_results_by_cycle[cyc])
        poll_shares = {b: float(row[b]) for b in blocs}
        poll_alr = _to_alr(poll_shares)
        pollster_errors.setdefault(str(row["pollster"]), []).append(poll_alr - actual_alr)

    if not pollster_errors:
        return {
            "description": "Empirical pollster bias priors (ALR-scale offset relative to official results)",
            "prior_sd_alr": prior_sd_alr,
            "pollsters": {},
        }

    pollster_names = sorted(pollster_errors)
    raw_means = np.vstack([np.mean(pollster_errors[p], axis=0) for p in pollster_names])
    # Center across pollsters to separate house effects from national industry error
    centered = raw_means - raw_means.mean(axis=0, keepdims=True)

    pollsters_payload: dict[str, dict[str, float]] = {}
    for i, p in enumerate(pollster_names):
        pollsters_payload[p] = {
            b: round(float(centered[i, j]), 4)
            for j, b in enumerate(non_ref_blocs)
        }

    return {
        "description": "Empirical pollster bias priors (ALR-scale offset relative to industry consensus, averaged from 2017/2022/2024 final-poll errors)",
        "prior_sd_alr": prior_sd_alr,
        "cycles_calibrated": sorted(official_results_by_cycle),
        "pollsters": pollsters_payload,
    }


def save_empirical_house_priors(
    priors: dict[str, Any],
    output_path: Path | None = None,
) -> Path:
    """Persist computed empirical house priors JSON."""
    target = output_path or (HISTORICAL_DIR / "polls" / "empirical_house_priors.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(priors, f, ensure_ascii=False, indent=2)
    return target
