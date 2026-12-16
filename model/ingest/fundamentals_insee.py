"""INSEE BDM macroeconomic series, executive approval scraper, and 577-circonscription census MRP builder."""

from __future__ import annotations

import io
import json
import logging
import re
import zipfile
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from bs4 import BeautifulSoup
from lxml import etree

from model.config import HISTORICAL_DIR, RAW_DIR, REFERENCE_DIR, ModelConfig, load_config
from model.ingest.datagouv import load_577_constituencies, normalize_circo_id, normalize_commune_code, normalize_dept_code
from model.ingest.http import create_session, decode_bytes, fetch_bytes, fetch_json, fetch_text
from model.ingest.schema import normalize_pollster_name, strip_accents_lower
from model.ingest.wikipedia import _clean_pct, _clean_sample, _extract_table_context, _parse_date_cell

logger = logging.getLogger(__name__)

# INSEE BDM SDMX series IDs
INSEE_BDM_SERIES: dict[str, dict[str, Any]] = {
    "inflation_yoy_pct": {
        "idbank": "001769682",  # IPC ensemble (base 2015) or fallback 001759970
        "fallback_idbanks": ("001759970",),
        "transform": "yoy_monthly",
        "url_template": "https://bdm.insee.fr/series/sdmx/data/SERIES_BDM/{idbank}?lastNObservations=36",
    },
    "unemployment_rate_pct": {
        "idbank": "001688527",  # Taux de chômage BIT France entière
        "fallback_idbanks": (),
        "transform": "level",
        "url_template": "https://bdm.insee.fr/series/sdmx/data/SERIES_BDM/{idbank}?lastNObservations=24",
    },
    "gdp_growth_yoy_pct": {
        "idbank": "010565692",  # PIB en volume (chaîné)
        "fallback_idbanks": ("010548518",),
        "transform": "yoy_quarterly",
        "url_template": "https://bdm.insee.fr/series/sdmx/data/SERIES_BDM/{idbank}?lastNObservations=24",
    },
}

APPROVAL_URLS: list[tuple[str, str]] = [
    ("wikipedia_en", "https://en.wikipedia.org/wiki/Opinion_polling_on_the_Emmanuel_Macron_presidency"),
    ("wikipedia_fr", "https://fr.wikipedia.org/wiki/Liste_de_sondages_sur_la_popularit%C3%A9_d%27Emmanuel_Macron"),
]

# Official data.gouv.fr APIs for commune -> circonscription mapping & INSEE commune demographics
COMMUNE_CIRCO_APIS: tuple[str, ...] = (
    "https://www.data.gouv.fr/api/1/datasets/contours-geographiques-des-circonscriptions-legislatives/",
    "https://www.data.gouv.fr/api/1/datasets/circonscriptions-legislatives-table-de-correspondance-des-communes/",
)

INSEE_COMMUNE_FILOSOFI_APIS: tuple[str, ...] = (
    "https://www.data.gouv.fr/api/1/datasets/revenus-pauvrete-et-niveau-de-vie-des-menages-par-commune-filosofi/",
    "https://www.data.gouv.fr/api/1/datasets/population-francaise-par-commune/",
)


def parse_insee_sdmx_xml(xml_bytes: bytes) -> pd.DataFrame:
    """Parse INSEE BDM SDMX XML response into sorted `(period, value)` DataFrame."""
    if not xml_bytes or not xml_bytes.strip():
        return pd.DataFrame(columns=["period", "value"])

    parser = etree.XMLParser(resolve_entities=False, no_network=True, recover=True)
    root = etree.fromstring(xml_bytes, parser=parser)
    if root is None:
        return pd.DataFrame(columns=["period", "value"])

    records: list[dict[str, Any]] = []
    # Match any <Obs> regardless of SDMX Generic/StructureSpecific namespace
    for elem in root.iter():
        local_name = etree.QName(elem).localname.lower() if isinstance(elem.tag, str) else ""
        if local_name != "obs":
            continue
        period = elem.attrib.get("TIME_PERIOD") or elem.attrib.get("time_period")
        obs_val = elem.attrib.get("OBS_VALUE") or elem.attrib.get("obs_value")

        if period is None or obs_val is None:
            # Handle SDMX GenericData nested ObsDimension / ObsValue
            for child in elem:
                c_name = etree.QName(child).localname.lower() if isinstance(child.tag, str) else ""
                if c_name == "obsdimension":
                    period = child.attrib.get("value")
                elif c_name == "obsvalue":
                    obs_val = child.attrib.get("value")

        if period and obs_val not in (None, "", "NaN", "nan"):
            try:
                records.append({"period": str(period).strip(), "value": float(str(obs_val).replace(",", "."))})
            except ValueError:
                continue

    if not records:
        return pd.DataFrame(columns=["period", "value"])
    return pd.DataFrame(records).drop_duplicates(subset=["period"]).sort_values("period").reset_index(drop=True)


def _compute_latest_metric(df: pd.DataFrame, transform: str) -> float | None:
    if df.empty:
        return None
    vals = df["value"].to_numpy(dtype=float)
    if transform == "level":
        return round(float(vals[-1]), 2)
    if transform == "yoy_monthly":
        if len(vals) >= 13 and vals[-13] > 0:
            return round(float((vals[-1] / vals[-13] - 1.0) * 100.0), 2)
        return None
    if transform == "yoy_quarterly":
        if len(vals) >= 4 and np.median(np.abs(vals[-min(8, len(vals)):])) < 15.0:
            # Series is already quarterly % change (QoQ); sum last 4 quarters for YoY
            return round(float(np.clip(np.sum(vals[-4:]), -10.0, 10.0)), 2)
        if len(vals) >= 5 and vals[-5] > 0:
            return round(float(np.clip((vals[-1] / vals[-5] - 1.0) * 100.0, -10.0, 10.0)), 2)
        return None
    return round(float(vals[-1]), 2)


def fetch_insee_macro_indicators(
    fetch_online: bool = True,
    cache_dir: Path | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Fetch INSEE BDM macroeconomic series (CPI inflation, ILO unemployment, GDP growth)."""
    raw_cache = cache_dir or (RAW_DIR / "insee")
    results: dict[str, Any] = {"latest": {}, "series": {}}

    if not fetch_online:
        return results

    session = create_session()
    try:
        for metric, spec in INSEE_BDM_SERIES.items():
            idbanks = (spec["idbank"], *spec.get("fallback_idbanks", ()))
            for idbank in idbanks:
                url = spec["url_template"].format(idbank=idbank)
                cache_path = raw_cache / f"bdm_{idbank}.xml"
                try:
                    xml_bytes = fetch_bytes(
                        url,
                        cache_path=cache_path,
                        timeout=20,
                        force_refresh=force_refresh,
                        session=session,
                    )
                    df = parse_insee_sdmx_xml(xml_bytes)
                    if df.empty:
                        continue
                    latest_val = _compute_latest_metric(df, spec["transform"])
                    if latest_val is not None:
                        results["latest"][metric] = latest_val
                        results["series"][metric] = df.to_dict(orient="records")
                        break
                except Exception as exc:
                    logger.warning("INSEE BDM fetch failed for %s (%s): %s", metric, idbank, exc)
    finally:
        session.close()

    return results


def parse_approval_html(html: str, config: ModelConfig | None = None) -> pd.DataFrame:
    """Parse executive approval polling tables from EN or FR Wikipedia HTML."""
    cfg = config or load_config()
    soup = BeautifulSoup(html, "lxml")
    tables = soup.find_all("table", class_="wikitable")
    rows: list[dict[str, Any]] = []

    for tbl in tables:
        _, ctx_year = _extract_table_context(tbl)
        default_year = ctx_year or (cfg.cycle - 1)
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

        cols_low = {strip_accents_lower(c): c for c in df.columns}
        pollster_col = next((cols_low[k] for k in cols_low if any(t in k for t in ("poll", "institut", "firm"))), None)
        date_col = next((cols_low[k] for k in cols_low if any(t in k for t in ("date", "fieldwork"))), None)
        sample_col = next((cols_low[k] for k in cols_low if any(t in k for t in ("sample", "echantillon", "size"))), None)
        app_col = next((cols_low[k] for k in cols_low if any(t in k for t in ("approv", "satisf", "favorable", "confiance", "oui"))), None)
        dis_col = next((cols_low[k] for k in cols_low if any(t in k for t in ("disapprov", "dissatisf", "mecont", "defavor", "non"))), None)

        if not pollster_col or not date_col or not app_col:
            continue

        for _, r in df.iterrows():
            raw_pollster = re.sub(r"\[[^\]]*\]", "", str(r[pollster_col])).strip()
            if not raw_pollster or strip_accents_lower(raw_pollster) in {"nan", "polling firm", "institut"}:
                continue
            s_date, e_date = _parse_date_cell(r[date_col], default_year=default_year)
            if not e_date:
                continue
            app_val = _clean_pct(r[app_col])
            if app_val <= 0.0:
                continue
            dis_val = _clean_pct(r[dis_col]) if dis_col else max(0.0, round(100.0 - app_val, 1))
            sample_size = _clean_sample(r[sample_col]) if sample_col else 1000
            mid_dt = pd.to_datetime(s_date or e_date) + (pd.to_datetime(e_date) - pd.to_datetime(s_date or e_date)) / 2
            rows.append(
                {
                    "pollster": normalize_pollster_name(raw_pollster, cfg),
                    "fieldwork_start": s_date or e_date,
                    "fieldwork_end": e_date,
                    "mid_date": mid_dt.strftime("%Y-%m-%d"),
                    "sample_size": sample_size,
                    "approve_pct": round(app_val, 2),
                    "disapprove_pct": round(dis_val, 2),
                    "net_approval_pp": round(app_val - dis_val, 2),
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=[
                "pollster",
                "fieldwork_start",
                "fieldwork_end",
                "mid_date",
                "sample_size",
                "approve_pct",
                "disapprove_pct",
                "net_approval_pp",
            ]
        )
    out = pd.DataFrame(rows).drop_duplicates(subset=["pollster", "fieldwork_end", "approve_pct"])
    return out.sort_values(["mid_date", "pollster"]).reset_index(drop=True)


def fetch_executive_approval(
    fetch_online: bool = True,
    config: ModelConfig | None = None,
    output_path: Path | None = None,
    timeout: int = 15,
) -> tuple[pd.DataFrame, float | None]:
    """Fetch executive approval polling series and compute recency-weighted approval rating."""
    cfg = config or load_config()
    target_csv = output_path or (HISTORICAL_DIR / "fundamentals" / "executive_approval.csv")

    if not fetch_online:
        if target_csv.exists():
            df = pd.read_csv(target_csv)
            latest = _recency_weighted_approval(df)
            return df, latest
        return parse_approval_html("", cfg), None

    frames: list[pd.DataFrame] = []
    session = create_session()
    try:
        for _, url in APPROVAL_URLS:
            try:
                html = fetch_text(url, timeout=timeout, session=session)
                parsed = parse_approval_html(html, cfg)
                if not parsed.empty:
                    frames.append(parsed)
            except Exception as exc:
                logger.warning("Executive approval fetch failed for %s: %s", url, exc)
    finally:
        session.close()

    if not frames:
        return parse_approval_html("", cfg), None

    combined = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["pollster", "fieldwork_end"])
        .sort_values(["mid_date", "pollster"])
        .reset_index(drop=True)
    )
    target_csv.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(target_csv, index=False)
    return combined, _recency_weighted_approval(combined)


def _recency_weighted_approval(df: pd.DataFrame, half_life_days: float = 30.0) -> float | None:
    if df.empty or "approve_pct" not in df.columns:
        return None
    dts = pd.to_datetime(df["mid_date"], errors="coerce")
    valid = dts.notna() & df["approve_pct"].notna()
    if not valid.any():
        return None
    sub = df[valid].copy()
    sub_dts = dts[valid]
    days_ago = (sub_dts.max() - sub_dts).dt.total_seconds().to_numpy() / 86400.0
    weights = np.exp(-np.log(2.0) * days_ago / half_life_days) * np.sqrt(
        np.maximum(sub["sample_size"].to_numpy(dtype=float), 400.0) / 1000.0
    )
    vals = sub["approve_pct"].to_numpy(dtype=float)
    return round(float(np.sum(weights * vals) / np.sum(weights)), 2)


def update_fundamentals_yaml(
    fetch_online: bool = True,
    output_path: Path | None = None,
    config: ModelConfig | None = None,
) -> dict[str, Any]:
    """Update fundamentals_2027.yaml macro_indicators from live INSEE BDM & approval series."""
    cfg = config or load_config()
    ref_yaml = REFERENCE_DIR / "fundamentals_2027.yaml"
    target_yaml = output_path or ref_yaml

    source_yaml = target_yaml if target_yaml.exists() else ref_yaml
    with source_yaml.open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)

    if fetch_online:
        macro = fetch_insee_macro_indicators(fetch_online=True)
        for key, val in macro.get("latest", {}).items():
            payload["macro_indicators"][key] = float(val)

        _, latest_app = fetch_executive_approval(fetch_online=True, config=cfg)
        if latest_app is not None:
            payload["macro_indicators"]["incumbent_approval_pct"] = float(latest_app)

        payload["macro_indicators"]["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    target_yaml.parent.mkdir(parents=True, exist_ok=True)
    with target_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)
    return payload


def _read_tabular_bytes(raw_bytes: bytes) -> pd.DataFrame:
    if raw_bytes[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith((".csv", ".txt"))]
            if not names:
                return pd.DataFrame()
            raw_bytes = zf.read(names[0])
    text = decode_bytes(raw_bytes)
    first_line = text.splitlines()[0] if text else ""
    sep = ";" if first_line.count(";") >= first_line.count(",") else ","
    return pd.read_csv(io.StringIO(text), sep=sep, dtype=str)


def aggregate_insee_communes_to_577(
    commune_census_df: pd.DataFrame,
    commune_to_circo_df: pd.DataFrame,
    constituency_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate INSEE commune-level census/Filosofi indicators to all 577 circonscriptions."""
    ref = constituency_ref or load_577_constituencies(fetch_online=False)

    # Standardize commune_to_circo columns
    c2c = commune_to_circo_df.copy()
    c2c_cols = {strip_accents_lower(c): c for c in c2c.columns}
    cc_col = next((c2c_cols[k] for k in c2c_cols if "commune" in k and "code" in k), None) or next(
        (c2c_cols[k] for k in c2c_cols if k in {"codgeo", "insee", "com"}), None
    )
    dept_col = next((c2c_cols[k] for k in c2c_cols if "departement" in k or k in {"dep", "code_dept"}), None)
    circo_col = next((c2c_cols[k] for k in c2c_cols if "circo" in k or k in {"code_circonscription", "id_circo"}), None)
    if not cc_col or not circo_col:
        raise ValueError("commune_to_circo_df must contain commune code and circonscription columns")

    map_df = pd.DataFrame()
    if dept_col:
        map_df["commune_code"] = [
            normalize_commune_code(d, c) for d, c in zip(c2c[dept_col], c2c[cc_col])
        ]
        map_df["circo_id"] = [
            normalize_circo_id(d, ci) for d, ci in zip(c2c[dept_col], c2c[circo_col])
        ]
    else:
        map_df["commune_code"] = c2c[cc_col].astype(str).str.strip().str.upper()
        map_df["circo_id"] = c2c[circo_col].astype(str).str.strip().str.upper()
    map_df = map_df.drop_duplicates(subset=["commune_code"])

    # Standardize commune census indicators
    cen = commune_census_df.copy()
    cen_cols = {strip_accents_lower(c): c for c in cen.columns}
    cen_cc = next((cen_cols[k] for k in cen_cols if "commune" in k and "code" in k), None) or next(
        (cen_cols[k] for k in cen_cols if k in {"codgeo", "insee", "com"}), None
    )
    if not cen_cc:
        raise ValueError("commune_census_df must contain a commune code column (e.g. commune_code or CODGEO)")

    cen_df = pd.DataFrame()
    cen_df["commune_code"] = cen[cen_cc].astype(str).str.strip().str.upper()

    pop_col = next((cen_cols[k] for k in cen_cols if k in {"population", "pop", "pmun", "ptot"} or "pop" in k), None)
    cen_df["population"] = pd.to_numeric(cen[pop_col], errors="coerce").fillna(1.0).clip(lower=1.0) if pop_col else 1.0

    urban_col = next((cen_cols[k] for k in cen_cols if "urban" in k or "dens" in k), None)
    ed_col = next((cen_cols[k] for k in cen_cols if "higher_ed" in k or "dipl" in k or "sup" in k), None)
    age_col = next((cen_cols[k] for k in cen_cols if "60" in k or "senior" in k or "age_60plus" in k), None)
    inc_col = next((cen_cols[k] for k in cen_cols if "income" in k or "revenu" in k or "med" in k), None)

    def _to_unit_share(series: pd.Series, default: float) -> pd.Series:
        vals = pd.to_numeric(series, errors="coerce").fillna(default)
        if vals.max() > 1.5:
            vals = vals / 100.0
        return vals.clip(0.0, 1.0)

    cen_df["urban_index"] = _to_unit_share(cen[urban_col], 0.5) if urban_col else 0.5
    cen_df["higher_ed"] = _to_unit_share(cen[ed_col], 0.35) if ed_col else 0.35
    cen_df["age_60plus"] = _to_unit_share(cen[age_col], 0.27) if age_col else 0.27

    if inc_col:
        raw_inc = pd.to_numeric(cen[inc_col], errors="coerce")
        cen_df["raw_income"] = raw_inc
    else:
        cen_df["raw_income"] = np.nan

    merged = map_df.merge(cen_df, on="commune_code", how="inner")

    # Aggregate by circo_id using population weights
    circo_stats: dict[str, dict[str, float]] = {}
    if not merged.empty:
        for cid, grp in merged.groupby("circo_id"):
            w = grp["population"].to_numpy(dtype=float)
            w_sum = max(w.sum(), 1.0)
            stat = {
                "population": float(w.sum()),
                "urban_index": float(np.sum(w * grp["urban_index"].to_numpy(dtype=float)) / w_sum),
                "higher_ed": float(np.sum(w * grp["higher_ed"].to_numpy(dtype=float)) / w_sum),
                "age_60plus": float(np.sum(w * grp["age_60plus"].to_numpy(dtype=float)) / w_sum),
            }
            valid_inc = grp["raw_income"].notna()
            if valid_inc.any():
                w_inc = grp.loc[valid_inc, "population"].to_numpy(dtype=float)
                v_inc = grp.loc[valid_inc, "raw_income"].to_numpy(dtype=float)
                stat["raw_income"] = float(np.sum(w_inc * v_inc) / max(w_inc.sum(), 1.0))
            circo_stats[str(cid)] = stat

    # Normalize raw_income to [0.05, 0.95] across observed circos (if in EUR > 1.5)
    raw_incomes = [s["raw_income"] for s in circo_stats.values() if "raw_income" in s]
    if raw_incomes:
        inc_arr = np.array(raw_incomes, dtype=float)
        is_eur = float(np.nanmax(inc_arr)) > 1.5
        if is_eur:
            p02, p98 = float(np.percentile(inc_arr, 2)), float(np.percentile(inc_arr, 98))
            span = max(p98 - p02, 1.0)
            for s in circo_stats.values():
                if "raw_income" in s:
                    s["median_income_eur"] = round(s["raw_income"], 0)
                    s["income_norm"] = float(np.clip(0.05 + 0.90 * (s["raw_income"] - p02) / span, 0.05, 0.95))
        else:
            for s in circo_stats.values():
                if "raw_income" in s:
                    s["income_norm"] = float(np.clip(s["raw_income"], 0.0, 1.0))

    # Load existing reference demographics as fallback for DOM-TOM / Français de l'étranger (99-XX)
    fallback_map: dict[str, dict[str, Any]] = {}
    ref_demog_path = REFERENCE_DIR / "insee_demographics_577.json"
    if ref_demog_path.exists():
        with ref_demog_path.open("r", encoding="utf-8") as f:
            fallback_map = {c["id"]: c for c in json.load(f).get("constituencies", [])}

    rows: list[dict[str, Any]] = []
    for c in ref["constituencies"]:
        cid = c["id"]
        dept_code = c["dept_code"]
        fb = fallback_map.get(cid, {})
        st = circo_stats.get(cid)
        if st:
            row = {
                "id": cid,
                "dept_code": dept_code,
                "urban_index": round(float(np.clip(st["urban_index"], 0.0, 1.0)), 4),
                "higher_ed": round(float(np.clip(st["higher_ed"], 0.0, 1.0)), 4),
                "age_60plus": round(float(np.clip(st["age_60plus"], 0.0, 1.0)), 4),
                "income_norm": round(float(np.clip(st.get("income_norm", fb.get("income_norm", 0.5)), 0.0, 1.0)), 4),
                "population": int(round(st["population"])),
                "source": "insee_communes",
            }
            if "median_income_eur" in st:
                row["median_income_eur"] = int(st["median_income_eur"])
        else:
            row = {
                "id": cid,
                "dept_code": dept_code,
                "urban_index": float(fb.get("urban_index", 0.50)),
                "higher_ed": float(fb.get("higher_ed", 0.35)),
                "age_60plus": float(fb.get("age_60plus", 0.27)),
                "income_norm": float(fb.get("income_norm", 0.50)),
                "population": int(c.get("inscrits", 85000)),
                "source": "reference_fallback",
            }
        rows.append(row)

    return {
        "total_constituencies": len(rows),
        "mapped_from_communes": len(circo_stats),
        "constituencies": rows,
    }


def build_insee_demographics_577(
    fetch_online: bool = True,
    output_path: Path | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Build or refresh 577-circonscription INSEE demographic covariates for MRP."""
    ref_path = REFERENCE_DIR / "insee_demographics_577.json"
    target = output_path or ref_path

    if not fetch_online:
        if target.exists():
            with target.open("r", encoding="utf-8") as f:
                return json.load(f)
        if ref_path.exists():
            with ref_path.open("r", encoding="utf-8") as f:
                return json.load(f)
        from model.bayesian.mrp import build_or_load_insee_demographics
        return build_or_load_insee_demographics(path=target)

    session = create_session()
    raw_cache = RAW_DIR / "insee"
    try:
        comm_circo_df = pd.DataFrame()
        for api_url in COMMUNE_CIRCO_APIS:
            try:
                meta = fetch_json(api_url, timeout=20, force_refresh=force_refresh, session=session)
                for res in meta.get("resources", []):
                    url = str(res.get("url") or "")
                    fmt = str(res.get("format") or "").lower()
                    if fmt in {"csv", "txt", "zip"} or url.lower().endswith((".csv", ".txt", ".zip")):
                        raw_bytes = fetch_bytes(
                            url,
                            cache_path=raw_cache / "commune_to_circo.dat",
                            timeout=45,
                            force_refresh=force_refresh,
                            session=session,
                        )
                        df_cand = _read_tabular_bytes(raw_bytes)
                        cols_low = " ".join(strip_accents_lower(c) for c in df_cand.columns)
                        if "circo" in cols_low and ("commune" in cols_low or "codgeo" in cols_low):
                            comm_circo_df = df_cand
                            break
                if not comm_circo_df.empty:
                    break
            except Exception as exc:
                logger.debug("Commune->circo API failed (%s): %s", api_url, exc)

        census_df = pd.DataFrame()
        for api_url in INSEE_COMMUNE_FILOSOFI_APIS:
            try:
                meta = fetch_json(api_url, timeout=20, force_refresh=force_refresh, session=session)
                for res in meta.get("resources", []):
                    url = str(res.get("url") or "")
                    fmt = str(res.get("format") or "").lower()
                    if fmt in {"csv", "txt", "zip"} or url.lower().endswith((".csv", ".txt", ".zip")):
                        raw_bytes = fetch_bytes(
                            url,
                            cache_path=raw_cache / "insee_commune_census.dat",
                            timeout=60,
                            force_refresh=force_refresh,
                            session=session,
                        )
                        df_cand = _read_tabular_bytes(raw_bytes)
                        if not df_cand.empty:
                            census_df = df_cand
                            break
                if not census_df.empty:
                    break
            except Exception as exc:
                logger.debug("INSEE commune API failed (%s): %s", api_url, exc)

        if not comm_circo_df.empty and not census_df.empty:
            payload = aggregate_insee_communes_to_577(census_df, comm_circo_df)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            return payload
    except Exception as exc:
        logger.warning("Online INSEE 577 build failed (%s); falling back to bundled demographics.", exc)
    finally:
        session.close()

    if ref_path.exists():
        with ref_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    from model.bayesian.mrp import build_or_load_insee_demographics
    return build_or_load_insee_demographics(path=target)
