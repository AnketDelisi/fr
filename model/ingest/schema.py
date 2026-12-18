"""Schema validation, candidate/nuance resolution, pollster normalization, and deduplication."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Sequence

import numpy as np
import pandas as pd

from model.config import ModelConfig, load_config


VALID_ELECTIONS = ("presidential_r1", "presidential_r2", "legislative_r1", "legislative_r2")
VALID_MODES = ("online", "cati", "likely_voter")

# Empirical French pollster ratios (effectif utile / headline sample size) per Commission des sondages notices
EFFECTIF_UTILE_RATIOS: dict[str, float] = {
    "Ifop": 0.68,
    "Ipsos": 0.70,
    "Elabe": 0.67,
    "OpinionWay": 0.66,
    "Cluster17": 0.72,
    "Harris Interactive": 0.66,
    "Odoxa": 0.65,
    "CSA": 0.66,
}
DEFAULT_EFFECTIF_UTILE_RATIO = 0.67


def compute_effective_sample_size(pollster: str, sample_size: int | float) -> int:
    """Estimate Commission des sondages effectif utile (certain voters expressing an intention)."""
    ratio = EFFECTIF_UTILE_RATIOS.get(str(pollster).strip(), DEFAULT_EFFECTIF_UTILE_RATIO)
    return max(150, int(round(float(sample_size) * ratio)))

# Official Ministère de l'Intérieur nuance codes & common Wikipedia party abbreviations -> 8 canonical blocs
NUANCE_TO_BLOC: dict[str, str] = {
    # EXG
    "EXG": "EXG",
    "DXG": "EXG",
    "LO": "EXG",
    "NPA": "EXG",
    "POID": "EXG",
    # LFI
    "FI": "LFI",
    "LFI": "LFI",
    # SOC_ECO
    "SOC": "SOC_ECO",
    "PS": "SOC_ECO",
    "ECO": "SOC_ECO",
    "VEC": "SOC_ECO",
    "EELV": "SOC_ECO",
    "LE": "SOC_ECO",
    "COM": "SOC_ECO",
    "PCF": "SOC_ECO",
    "RDG": "SOC_ECO",
    "PRG": "SOC_ECO",
    "DVG": "SOC_ECO",
    "UG": "SOC_ECO",
    "NUP": "SOC_ECO",
    "NUPES": "SOC_ECO",
    "NFP": "SOC_ECO",
    "SOC_ECO": "SOC_ECO",
    "PP": "SOC_ECO",
    "G.S": "SOC_ECO",
    "GEN": "SOC_ECO",
    # CEN
    "ENS": "CEN",
    "REM": "CEN",
    "LREM": "CEN",
    "RE": "CEN",
    "MDM": "CEN",
    "MODEM": "CEN",
    "HOR": "CEN",
    "DVC": "CEN",
    "UDI": "CEN",
    "CEN": "CEN",
    "PRV": "CEN",
    "AGIR": "CEN",
    # LR
    "LR": "LR",
    "UMP": "LR",
    "DVD": "LR",
    "UDC": "LR",
    "LC": "LR",
    # RN
    "RN": "RN",
    "FN": "RN",
    "UXD": "RN",
    "UDR": "RN",
    # REC
    "REC": "REC",
    "EXD": "REC",
    "DXD": "REC",
    "DSV": "REC",
    "DLF": "REC",
    "LP": "REC",
    # DIV
    "DIV": "DIV",
    "REG": "DIV",
    "AUT": "DIV",
    "ECO_DIV": "DIV",
    "GJ": "DIV",
    "SE": "DIV",
}

# Canonical French presidential / political figures (2017, 2022, 2027)
CANONICAL_CANDIDATES: tuple[tuple[str, str, str], ...] = (
    # (accent-stripped substring match, canonical surname, canonical bloc)
    ("le pen", "Le Pen", "RN"),
    ("bardella", "Bardella", "RN"),
    ("melenchon", "Mélenchon", "LFI"),
    ("bompard", "Bompard", "LFI"),
    ("panot", "Panot", "LFI"),
    ("guetta", "Guetté", "LFI"),
    ("philippe", "Philippe", "CEN"),
    ("attal", "Attal", "CEN"),
    ("darmanin", "Darmanin", "CEN"),
    ("bayrou", "Bayrou", "CEN"),
    ("macron", "Macron", "CEN"),
    ("borne", "Borne", "CEN"),
    ("le maire", "Le Maire", "CEN"),
    ("glucksmann", "Glucksmann", "SOC_ECO"),
    ("faure", "Faure", "SOC_ECO"),
    ("tondelier", "Tondelier", "SOC_ECO"),
    ("roussel", "Roussel", "SOC_ECO"),
    ("ruffin", "Ruffin", "SOC_ECO"),
    ("hollande", "Hollande", "SOC_ECO"),
    ("cazeneuve", "Cazeneuve", "SOC_ECO"),
    ("jadot", "Jadot", "SOC_ECO"),
    ("hidalgo", "Hidalgo", "SOC_ECO"),
    ("hamon", "Hamon", "SOC_ECO"),
    ("retailleau", "Retailleau", "LR"),
    ("wauquiez", "Wauquiez", "LR"),
    ("bertrand", "Bertrand", "LR"),
    ("pecresse", "Pécresse", "LR"),
    ("barnier", "Barnier", "LR"),
    ("lisnard", "Lisnard", "LR"),
    ("bellamy", "Bellamy", "LR"),
    ("fillon", "Fillon", "LR"),
    ("ciotti", "Ciotti", "RN"),
    ("zemmour", "Zemmour", "REC"),
    ("marechal", "Maréchal", "REC"),
    ("knafo", "Knafo", "REC"),
    ("dupont-aignan", "Dupont-Aignan", "REC"),
    ("dupont aignan", "Dupont-Aignan", "REC"),
    ("arthaud", "Arthaud", "EXG"),
    ("poutou", "Poutou", "EXG"),
    ("lassalle", "Lassalle", "DIV"),
    ("asselineau", "Asselineau", "DIV"),
    ("cheminade", "Cheminade", "DIV"),
    ("villepin", "Villepin", "DIV"),
)


def strip_accents_lower(text: str) -> str:
    """Lowercase and strip Unicode combining diacritics for robust French matching."""
    norm = unicodedata.normalize("NFKD", str(text))
    stripped = "".join(ch for ch in norm if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped).strip().lower()


def _clean_cell_text(raw: object) -> str:
    text = re.sub(r"\[[^\]]*\]", "", str(raw or ""))
    text = re.sub(r"\([^)]*\)", "", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_candidate_name(raw: str) -> str:
    """Clean footnotes/party tags and map known French political figures to canonical names."""
    cleaned = _clean_cell_text(raw)
    if not cleaned:
        return ""
    low = strip_accents_lower(cleaned)
    for needle, canonical, _ in CANONICAL_CANDIDATES:
        if needle in low:
            return canonical
    return cleaned


def resolve_candidate_bloc(name_or_nuance: str, config: ModelConfig | None = None) -> str | None:
    """Resolve a candidate name, party label, or official nuance code to a canonical 8-bloc ID."""
    cfg = config or load_config()
    raw = _clean_cell_text(name_or_nuance)
    if not raw:
        return None

    upper_code = raw.upper().strip()
    if upper_code in cfg.bloc_ids:
        return upper_code
    if upper_code in NUANCE_TO_BLOC:
        return NUANCE_TO_BLOC[upper_code]

    low = strip_accents_lower(raw)
    # 1. Known political figure surnames
    for needle, _, bloc in CANONICAL_CANDIDATES:
        if needle in low:
            return bloc

    # 2. Exact or word-level alias match from blocs.yaml
    for b in cfg.blocs:
        aliases = [b.id, b.name, b.short_name, *b.aliases]
        for alias in aliases:
            a_low = strip_accents_lower(alias)
            if not a_low:
                continue
            if low == a_low:
                return b.id
            if len(a_low) >= 4 and a_low in low:
                return b.id
            if len(a_low) >= 2 and re.search(rf"\b{re.escape(a_low)}\b", low):
                return b.id

    # 3. Token-level nuance lookup (e.g. "NFP / PS" or "ENS (Horizons)")
    for token in re.split(r"[/,;|\s]+", str(name_or_nuance).upper()):
        tok = re.sub(r"[^A-Z0-9_.]", "", token)
        if tok in NUANCE_TO_BLOC:
            return NUANCE_TO_BLOC[tok]

    return None


def infer_scenario_id(candidates: Sequence[str], context: str = "") -> str:
    """Deterministically derive a canonical R1 candidate-scenario slug from active candidates."""
    normed = [normalize_candidate_name(c) for c in candidates if str(c).strip()]
    low_set = {strip_accents_lower(c) for c in normed if c}
    ctx_low = strip_accents_lower(context)

    if not low_set and not ctx_low:
        return "baseline"

    # Detect RN lead candidate
    if "bardella" in low_set or "bardella" in ctx_low:
        rn_lead = "bardella"
    elif "le pen" in low_set or "le pen" in ctx_low:
        rn_lead = "lepen"
    else:
        rn_lead = ""

    # Detect united left vs split left
    united_left = (
        ("united left" in ctx_low or "union de la gauche" in ctx_low or "candidat unique" in ctx_low)
        or (
            "melenchon" not in low_set
            and any(k in low_set for k in ("glucksmann", "faure", "ruffin", "tondelier", "hollande"))
        )
    )

    # Detect center lead candidate
    if "attal" in low_set or "attal" in ctx_low:
        cen_lead = "attal"
    elif "darmanin" in low_set or "darmanin" in ctx_low:
        cen_lead = "darmanin"
    elif "bayrou" in low_set or "bayrou" in ctx_low:
        cen_lead = "bayrou"
    elif "philippe" in low_set or "philippe" in ctx_low:
        cen_lead = "philippe"
    else:
        cen_lead = ""

    if united_left and rn_lead:
        return f"united_left_{rn_lead}"
    if cen_lead and rn_lead:
        return f"{cen_lead}_{rn_lead}"
    if "retailleau" in low_set and rn_lead:
        return f"retailleau_{rn_lead}"
    if rn_lead:
        return f"scenario_{rn_lead}"
    if cen_lead:
        return f"scenario_{cen_lead}"
    return "baseline"


def normalize_pollster_name(raw_name: str, config: ModelConfig) -> str:
    """Map raw pollster string (e.g. 'Ifop-Fiducial') to canonical pollster name."""
    cleaned = re.sub(r"\[[^\]]*\]", "", str(raw_name)).strip()
    lowered = strip_accents_lower(cleaned)
    for canonical, meta in config.pollsters.items():
        aliases = [canonical] + list(meta.get("aliases", []))
        for alias in aliases:
            if lowered == strip_accents_lower(alias):
                return canonical
    for canonical, meta in config.pollsters.items():
        aliases = [canonical] + list(meta.get("aliases", []))
        for alias in aliases:
            a_low = strip_accents_lower(alias)
            if a_low and a_low in lowered:
                return canonical
    return cleaned


def _normalize_mode(val: object) -> str:
    s = str(val).strip().lower() if pd.notna(val) else "online"
    if "cati" in s or "phone" in s or "tel" in s or "téléphone" in s:
        return "cati"
    if "likely" in s or "sure" in s or "certains" in s or "sûrs" in s:
        return "likely_voter"
    return "online"


def _compute_poll_id(row: pd.Series) -> str:
    if pd.notna(row.get("poll_id")) and str(row["poll_id"]).strip():
        return str(row["poll_id"]).strip()
    extra = (
        f"|{row.get('cycle', '')}"
        f"|{row.get('bloc_a', '')}|{row.get('bloc_b', '')}"
        f"|{row.get('candidate_a', '')}|{row.get('candidate_b', '')}"
        f"|{row.get('scenario', '')}"
    )
    key = (
        f"{row['election']}|{row['pollster']}|{row['fieldwork_start']}|"
        f"{row['fieldwork_end']}|{int(row['sample_size'])}{extra}"
    )
    return "poll_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def validate_and_normalize_polls(
    df: pd.DataFrame,
    config: ModelConfig | None = None,
) -> pd.DataFrame:
    """Validate, normalize, and deduplicate a polling DataFrame (R1 + R2, live + historical).

    - Normalizes pollster names via config aliases.
    - Parses fieldwork_start/end and computes mid_date.
    - Preserves `cycle`, `scenario`, `candidates`, `candidate_a`, `candidate_b`, and `mode`.
    - For R1 polls, normalizes 8 bloc shares to sum strictly to 1.0.
    - For `presidential_r2` polls, auto-resolves `bloc_a`/`bloc_b` from `candidate_a`/`candidate_b`
      if missing and normalizes `(share_a, share_b)` to sum to 1.0.
    """
    cfg = config or load_config()
    ordered_cols = [
        "poll_id",
        "cycle",
        "election",
        "pollster",
        "fieldwork_start",
        "fieldwork_end",
        "mid_date",
        "sample_size",
        "effective_sample_size",
        "methodology",
        "mode",
        "scenario",
        "candidates",
        "candidate_shares",
        "source",
        "candidate_a",
        "candidate_b",
        "bloc_a",
        "bloc_b",
        "share_a",
        "share_b",
        *cfg.bloc_ids,
    ]
    if df.empty:
        return pd.DataFrame(columns=ordered_cols)

    out = df.copy()
    required_base = {"election", "pollster", "fieldwork_end", "sample_size"}
    missing_base = required_base - set(out.columns)
    if missing_base:
        raise ValueError(f"Missing required poll columns: {sorted(missing_base)}")

    out["election"] = out["election"].astype(str).str.strip()
    out = out[out["election"].isin(VALID_ELECTIONS)].copy()
    if out.empty:
        return pd.DataFrame(columns=ordered_cols)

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

    if "cycle" not in out.columns:
        out["cycle"] = cfg.cycle
    out["cycle"] = pd.to_numeric(out["cycle"], errors="coerce").fillna(cfg.cycle).astype(int)

    out["sample_size"] = pd.to_numeric(out["sample_size"], errors="coerce").fillna(1000).astype(int)
    out = out[out["sample_size"] >= 200].copy()
    if out.empty:
        return pd.DataFrame(columns=ordered_cols)

    # Effectif utile: preserve valid explicit column, else impute via pollster Commission des sondages ratio
    computed_eff = pd.Series(
        [compute_effective_sample_size(p, n) for p, n in zip(out["pollster"], out["sample_size"])],
        index=out.index,
        dtype=int,
    )
    if "effective_sample_size" in out.columns:
        eff_raw = pd.to_numeric(out["effective_sample_size"], errors="coerce")
        valid_eff = eff_raw.notna() & (eff_raw >= 150) & (eff_raw <= out["sample_size"])
        out["effective_sample_size"] = np.where(valid_eff, eff_raw.fillna(0).round().astype(int), computed_eff)
    else:
        out["effective_sample_size"] = computed_eff

    if "methodology" not in out.columns:
        out["methodology"] = "online"
    out["methodology"] = out["methodology"].fillna("online").astype(str)

    if "mode" not in out.columns:
        out["mode"] = out["methodology"].apply(_normalize_mode)
    else:
        out["mode"] = out["mode"].fillna(out["methodology"]).apply(_normalize_mode)

    if "scenario" not in out.columns:
        out["scenario"] = "baseline"
    out["scenario"] = out["scenario"].fillna("baseline").astype(str).str.strip()
    out.loc[out["scenario"] == "", "scenario"] = "baseline"

    if "candidates" not in out.columns:
        out["candidates"] = ""
    out["candidates"] = out["candidates"].fillna("").astype(str).str.strip()

    if "candidate_shares" not in out.columns:
        out["candidate_shares"] = "{}"
    out["candidate_shares"] = out["candidate_shares"].fillna("{}").astype(str).str.strip()
    out.loc[out["candidate_shares"] == "", "candidate_shares"] = "{}"

    if "source" not in out.columns:
        out["source"] = "unknown"
    out["source"] = out["source"].fillna("unknown").astype(str)

    for col in ("candidate_a", "candidate_b", "bloc_a", "bloc_b"):
        if col not in out.columns:
            out[col] = ""
        out[col] = out[col].fillna("").astype(str).str.strip()

    out["candidate_a"] = out["candidate_a"].apply(lambda c: normalize_candidate_name(c) if c else "")
    out["candidate_b"] = out["candidate_b"].apply(lambda c: normalize_candidate_name(c) if c else "")

    for col in ("share_a", "share_b"):
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).clip(lower=0.0)

    for bloc in cfg.bloc_ids:
        if bloc not in out.columns:
            out[bloc] = 0.0
        out[bloc] = pd.to_numeric(out[bloc], errors="coerce").fillna(0.0).clip(lower=0.0)

    is_r2 = out["election"] == "presidential_r2"
    keep_mask = np.ones(len(out), dtype=bool)

    r1_idx = out.index[~is_r2]
    if len(r1_idx) > 0:
        bloc_matrix = out.loc[r1_idx, list(cfg.bloc_ids)].to_numpy(dtype=float)
        row_sums = bloc_matrix.sum(axis=1)
        valid_r1 = row_sums > 0.0
        for pos, idx_val in enumerate(r1_idx):
            if not valid_r1[pos]:
                keep_mask[out.index.get_loc(idx_val)] = False
                continue
            vec = bloc_matrix[pos] / row_sums[pos]
            vec = np.maximum(vec, 1e-4)
            vec = vec / vec.sum()
            for j, bloc in enumerate(cfg.bloc_ids):
                out.at[idx_val, bloc] = round(float(vec[j]), 6)

    r2_idx = out.index[is_r2]
    valid_blocs = set(cfg.bloc_ids)
    for idx_val in r2_idx:
        ca = out.at[idx_val, "candidate_a"]
        cb = out.at[idx_val, "candidate_b"]
        ba = out.at[idx_val, "bloc_a"]
        bb = out.at[idx_val, "bloc_b"]
        if (not ba or ba not in valid_blocs) and ca:
            ba = resolve_candidate_bloc(ca, cfg) or ""
            out.at[idx_val, "bloc_a"] = ba
        if (not bb or bb not in valid_blocs) and cb:
            bb = resolve_candidate_bloc(cb, cfg) or ""
            out.at[idx_val, "bloc_b"] = bb

        sa = float(out.at[idx_val, "share_a"])
        sb = float(out.at[idx_val, "share_b"])
        if ba not in valid_blocs or bb not in valid_blocs or ba == bb or (sa + sb) <= 0.0:
            keep_mask[out.index.get_loc(idx_val)] = False
            continue
        tot = sa + sb
        out.at[idx_val, "share_a"] = round(sa / tot, 6)
        out.at[idx_val, "share_b"] = round(sb / tot, 6)
        if not out.at[idx_val, "candidates"] and ca and cb:
            out.at[idx_val, "candidates"] = f"{ca}|{cb}"
        if out.at[idx_val, "scenario"] == "baseline" and ca and cb:
            out.at[idx_val, "scenario"] = f"{strip_accents_lower(ca).replace(' ', '')}_vs_{strip_accents_lower(cb).replace(' ', '')}"
        for bloc in cfg.bloc_ids:
            out.at[idx_val, bloc] = 0.0

    out = out[keep_mask].copy()
    if out.empty:
        return pd.DataFrame(columns=ordered_cols)

    if "poll_id" not in out.columns:
        out["poll_id"] = ""
    out["poll_id"] = out.apply(_compute_poll_id, axis=1)

    source_priority = {
        "manual": 0,
        "manual_example": 1,
        "wikipedia_fr": 2,
        "wikipedia_en": 3,
        "wikipedia": 4,
        "seed": 5,
    }
    out["_prio"] = out["source"].map(lambda s: source_priority.get(s, 6))
    out = out.sort_values(["_prio", "mid_date", "pollster"]).drop_duplicates(
        subset=[
            "cycle",
            "election",
            "pollster",
            "fieldwork_end",
            "sample_size",
            "scenario",
            "candidate_a",
            "candidate_b",
            "bloc_a",
            "bloc_b",
        ],
        keep="first",
    )
    out = out.drop(columns=["_prio"]).sort_values(["cycle", "election", "mid_date", "pollster"]).reset_index(drop=True)
    return out[ordered_cols]


def map_candidate_columns_to_blocs(
    raw_df: pd.DataFrame,
    config: ModelConfig | None = None,
) -> pd.DataFrame:
    """Aggregate raw candidate/party columns into canonical bloc columns using config aliases."""
    cfg = config or load_config()
    out = pd.DataFrame(index=raw_df.index)
    meta_cols = (
        "poll_id",
        "cycle",
        "election",
        "pollster",
        "fieldwork_start",
        "fieldwork_end",
        "sample_size",
        "effective_sample_size",
        "methodology",
        "mode",
        "scenario",
        "candidates",
        "candidate_shares",
        "source",
        "candidate_a",
        "candidate_b",
        "bloc_a",
        "bloc_b",
        "share_a",
        "share_b",
    )
    for meta_col in meta_cols:
        if meta_col in raw_df.columns:
            out[meta_col] = raw_df[meta_col]

    for b_id in cfg.bloc_ids:
        out[b_id] = 0.0

    matched_cols: list[tuple[str, str]] = []
    for col in raw_df.columns:
        if col in meta_cols:
            continue
        col_str = str(col).strip()
        matched_bloc = resolve_candidate_bloc(col_str, cfg)
        if matched_bloc is not None:
            vals = pd.to_numeric(raw_df[col], errors="coerce").fillna(0.0).clip(lower=0.0)
            out[matched_bloc] = out[matched_bloc] + vals
            matched_cols.append((col_str, matched_bloc))

    # Populate per-row active candidate list, normalized candidate_shares JSON, and infer scenario
    if matched_cols:
        cand_lists: list[str] = []
        cand_share_jsons: list[str] = []
        inferred_scenarios: list[str] = []
        existing_scen = out["scenario"].fillna("baseline").astype(str) if "scenario" in out.columns else pd.Series("baseline", index=out.index)
        for idx in out.index:
            c_map: dict[str, float] = {}
            active: list[str] = []
            for col_name, _ in matched_cols:
                v = pd.to_numeric(raw_df.at[idx, col_name], errors="coerce")
                if pd.notna(v) and float(v) > 0:
                    cname = normalize_candidate_name(col_name)
                    if cname:
                        c_map[cname] = c_map.get(cname, 0.0) + float(v)
                        if cname not in active:
                            active.append(cname)
            tot_c = sum(c_map.values())
            if tot_c > 0:
                c_map = {k: round(val / tot_c, 5) for k, val in c_map.items()}
            cand_share_jsons.append(json.dumps(c_map, ensure_ascii=False))
            cand_lists.append("|".join(active))
            if existing_scen.at[idx] in ("", "baseline"):
                inferred_scenarios.append(infer_scenario_id(active))
            else:
                inferred_scenarios.append(existing_scen.at[idx])
        if "candidates" not in out.columns or (out["candidates"].fillna("") == "").all():
            out["candidates"] = cand_lists
        out["candidate_shares"] = cand_share_jsons
        if "election" in out.columns:
            is_pres_r1 = out["election"].astype(str) == "presidential_r1"
            if "scenario" not in out.columns:
                out["scenario"] = "baseline"
            out.loc[is_pres_r1, "scenario"] = pd.Series(inferred_scenarios, index=out.index)[is_pres_r1]

    return out


def validate_election_results_df(
    df: pd.DataFrame,
    level: str = "circonscription",
    config: ModelConfig | None = None,
) -> pd.DataFrame:
    """Validate and standardize official Ministère de l'Intérieur result DataFrames."""
    cfg = config or load_config()
    blocs = list(cfg.bloc_ids)
    base_cols = [
        "cycle",
        "election",
        "round",
        "dept_code",
        "circo_id",
    ]
    if level == "commune":
        base_cols.extend(["commune_code", "commune_name"])
    else:
        base_cols.append("circo_name")

    stat_cols = [
        "inscrits",
        "votants",
        "abstentions",
        "exprimes",
        "blancs_nuls",
        "turnout",
        *[f"votes_{b}" for b in blocs],
        *blocs,
        "winner_bloc",
        "finalist_a",
        "finalist_b",
        "share_a",
        "share_b",
    ]
    ordered_cols = [*base_cols, *stat_cols]
    if df.empty:
        return pd.DataFrame(columns=ordered_cols)

    out = df.copy()
    for col in ordered_cols:
        if col not in out.columns:
            if col in ("dept_code", "circo_id", "circo_name", "commune_code", "commune_name", "election", "winner_bloc", "finalist_a", "finalist_b"):
                out[col] = ""
            elif col in ("cycle", "round", "inscrits", "votants", "abstentions", "exprimes", "blancs_nuls") or col.startswith("votes_"):
                out[col] = 0
            else:
                out[col] = 0.0

    for int_col in ("cycle", "round", "inscrits", "votants", "abstentions", "exprimes", "blancs_nuls"):
        out[int_col] = pd.to_numeric(out[int_col], errors="coerce").fillna(0).astype(int)

    for b in blocs:
        vcol = f"votes_{b}"
        out[vcol] = pd.to_numeric(out[vcol], errors="coerce").fillna(0).clip(lower=0).astype(int)

    vote_mat = out[[f"votes_{b}" for b in blocs]].to_numpy(dtype=float)
    row_sums = vote_mat.sum(axis=1)
    valid = row_sums > 0
    shares_mat = np.zeros_like(vote_mat)
    shares_mat[valid] = vote_mat[valid] / row_sums[valid, None]
    for j, b in enumerate(blocs):
        out[b] = np.round(shares_mat[:, j], 6)

    out["turnout"] = np.where(
        out["inscrits"] > 0,
        np.round(out["votants"] / np.maximum(out["inscrits"], 1), 6),
        0.0,
    )
    top_idx = np.argmax(shares_mat, axis=1)
    out["winner_bloc"] = [blocs[i] if valid[r] else "" for r, i in enumerate(top_idx)]

    sort_keys = ["cycle", "election", "round", "circo_id"]
    if level == "commune":
        sort_keys.append("commune_code")
    return out[ordered_cols].sort_values(sort_keys).reset_index(drop=True)
