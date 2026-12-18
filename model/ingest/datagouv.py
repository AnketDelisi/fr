"""Official Ministère de l'Intérieur / data.gouv.fr historical results scraper & 577-seat builder."""

from __future__ import annotations

import csv
import io
import json
import logging
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from model.config import HISTORICAL_DIR, RAW_DIR, REFERENCE_DIR, ModelConfig, load_config
from model.ingest.http import create_session, decode_bytes, fetch_bytes, fetch_json
from model.ingest.schema import (
    NUANCE_TO_BLOC,
    resolve_candidate_bloc,
    strip_accents_lower,
    validate_election_results_df,
)

logger = logging.getLogger(__name__)

# Official data.gouv.fr dataset IDs (Ministère de l'Intérieur)
DATAGOUV_2024_LEG_DATASET_API = (
    "https://www.data.gouv.fr/api/1/datasets/"
    "elections-legislatives-des-30-juin-et-7-juillet-2024-resultats-definitifs-du-1er-tour/"
)

DATAGOUV_DATASETS: dict[tuple[str, int, int], dict[str, Any]] = {
    ("presidential", 2017, 1): {
        "api_urls": [
            "https://www.data.gouv.fr/api/1/datasets/election-presidentielle-des-23-avril-et-7-mai-2017-resultats-definitifs-du-1er-tour-par-circonscriptions-legislatives/",
            "https://www.data.gouv.fr/api/1/datasets/election-presidentielle-des-23-avril-et-7-mai-2017-resultats-definitifs-du-1er-tour/",
        ],
        "search_query": "election presidentielle 2017 resultats definitifs 1er tour",
    },
    ("presidential", 2017, 2): {
        "api_urls": [
            "https://www.data.gouv.fr/api/1/datasets/election-presidentielle-des-23-avril-et-7-mai-2017-resultats-definitifs-du-2eme-tour-par-circonscriptions-legislatives/",
            "https://www.data.gouv.fr/api/1/datasets/election-presidentielle-des-23-avril-et-7-mai-2017-resultats-definitifs-du-2eme-tour/",
        ],
        "search_query": "election presidentielle 2017 resultats definitifs 2eme tour",
    },
    ("presidential", 2022, 1): {
        "api_urls": [
            "https://www.data.gouv.fr/api/1/datasets/election-presidentielle-des-10-et-24-avril-2022-resultats-definitifs-du-1er-tour/",
        ],
        "search_query": "election presidentielle 2022 resultats definitifs 1er tour",
    },
    ("presidential", 2022, 2): {
        "api_urls": [
            "https://www.data.gouv.fr/api/1/datasets/election-presidentielle-des-10-et-24-avril-2022-resultats-definitifs-du-2nd-tour/",
            "https://www.data.gouv.fr/api/1/datasets/elections-presidentielles-2022-2eme-tour/",
        ],
        "search_query": "election presidentielle 2022 resultats definitifs 2nd tour",
    },
    ("legislative", 2022, 1): {
        "api_urls": [
            "https://www.data.gouv.fr/api/1/datasets/elections-legislatives-des-12-et-19-juin-2022-resultats-definitifs-du-1er-tour/",
        ],
        "search_query": "elections legislatives 2022 resultats definitifs 1er tour",
    },
    ("legislative", 2022, 2): {
        "api_urls": [
            "https://www.data.gouv.fr/api/1/datasets/elections-legislatives-des-12-et-19-juin-2022-resultats-definitifs-du-2eme-tour/",
        ],
        "search_query": "elections legislatives 2022 resultats definitifs 2eme tour",
    },
    ("legislative", 2024, 1): {
        "api_urls": [DATAGOUV_2024_LEG_DATASET_API],
        "search_query": "elections legislatives 2024 resultats definitifs 1er tour",
    },
    ("legislative", 2024, 2): {
        "api_urls": [
            "https://www.data.gouv.fr/api/1/datasets/elections-legislatives-des-30-juin-et-7-juillet-2024-resultats-definitifs-du-2nd-tour/",
            "https://www.data.gouv.fr/api/1/datasets/elections-legislatives-des-30-juin-et-7-juillet-2024-resultats-definitifs-du-2eme-tour/",
        ],
        "search_query": "elections legislatives 2024 resultats definitifs 2nd tour",
    },
}

# Ministère de l'Intérieur overseas / extraterritorial département codes
OVERSEAS_DEPT_MAP: dict[str, str] = {
    "ZA": "971",
    "ZB": "972",
    "ZC": "973",
    "ZD": "974",
    "ZM": "976",
    "ZN": "988",
    "ZP": "987",
    "ZS": "975",
    "ZW": "986",
    "ZX": "977",
    "ZZ": "99",
}

# Direct surname mapping for 2017 & 2022 presidential candidates
PRES_CANDIDATE_TO_BLOC: dict[str, str] = {
    "arthaud": "EXG",
    "poutou": "EXG",
    "melenchon": "LFI",
    "hamon": "SOC_ECO",
    "jadot": "SOC_ECO",
    "hidalgo": "SOC_ECO",
    "roussel": "SOC_ECO",
    "macron": "CEN",
    "fillon": "LR",
    "pecresse": "LR",
    "le pen": "RN",
    "zemmour": "REC",
    "dupont-aignan": "REC",
    "dupont aignan": "REC",
    "lassalle": "DIV",
    "asselineau": "DIV",
    "cheminade": "DIV",
}

# Complete list of all 107 French electoral territories & their exact seat counts totaling 577
# (Metropolitan départements 01-95 + 2A/2B, DOM-TOM 971-988, Français établis hors de France 99)
DEPARTEMENT_SEATS: list[tuple[str, str, str, int, str]] = [
    ("01", "Ain", "Auvergne-Rhône-Alpes", 5, "rural_right"),
    ("02", "Aisne", "Hauts-de-France", 5, "rn_strong"),
    ("03", "Allier", "Auvergne-Rhône-Alpes", 3, "rural_mixed"),
    ("04", "Alpes-de-Haute-Provence", "Provence-Alpes-Côte d'Azur", 2, "rn_strong"),
    ("05", "Hautes-Alpes", "Provence-Alpes-Côte d'Azur", 2, "rural_mixed"),
    ("06", "Alpes-Maritimes", "Provence-Alpes-Côte d'Azur", 9, "right_rn"),
    ("07", "Ardèche", "Auvergne-Rhône-Alpes", 3, "rural_mixed"),
    ("08", "Ardennes", "Grand Est", 3, "rn_strong"),
    ("09", "Ariège", "Occitanie", 2, "left_rural"),
    ("10", "Aube", "Grand Est", 3, "rn_strong"),
    ("11", "Aude", "Occitanie", 3, "rn_strong"),
    ("12", "Aveyron", "Occitanie", 3, "center_right"),
    ("13", "Bouches-du-Rhône", "Provence-Alpes-Côte d'Azur", 16, "polarized_rn_left"),
    ("14", "Calvados", "Normandie", 6, "center_left"),
    ("15", "Cantal", "Auvergne-Rhône-Alpes", 2, "rural_right"),
    ("16", "Charente", "Nouvelle-Aquitaine", 3, "center_left"),
    ("17", "Charente-Maritime", "Nouvelle-Aquitaine", 5, "center_right"),
    ("18", "Cher", "Centre-Val de Loire", 3, "rural_mixed"),
    ("19", "Corrèze", "Nouvelle-Aquitaine", 2, "left_rural"),
    ("2A", "Corse-du-Sud", "Corse", 2, "regional_right"),
    ("2B", "Haute-Corse", "Corse", 2, "regional_right"),
    ("21", "Côte-d'Or", "Bourgogne-Franche-Comté", 5, "center_right"),
    ("22", "Côtes-d'Armor", "Bretagne", 5, "center_left"),
    ("23", "Creuse", "Nouvelle-Aquitaine", 1, "left_rural"),
    ("24", "Dordogne", "Nouvelle-Aquitaine", 4, "left_rural"),
    ("25", "Doubs", "Bourgogne-Franche-Comté", 5, "center_right"),
    ("26", "Drôme", "Auvergne-Rhône-Alpes", 4, "rural_mixed"),
    ("27", "Eure", "Normandie", 5, "rn_strong"),
    ("28", "Eure-et-Loir", "Centre-Val de Loire", 4, "right_rn"),
    ("29", "Finistère", "Bretagne", 8, "center_left"),
    ("30", "Gard", "Occitanie", 6, "rn_strong"),
    ("31", "Haute-Garonne", "Occitanie", 10, "urban_left"),
    ("32", "Gers", "Occitanie", 2, "left_rural"),
    ("33", "Gironde", "Nouvelle-Aquitaine", 12, "center_left"),
    ("34", "Hérault", "Occitanie", 9, "polarized_rn_left"),
    ("35", "Ille-et-Vilaine", "Bretagne", 8, "center_left"),
    ("36", "Indre", "Centre-Val de Loire", 2, "rural_right"),
    ("37", "Indre-et-Loire", "Centre-Val de Loire", 5, "center_left"),
    ("38", "Isère", "Auvergne-Rhône-Alpes", 10, "urban_left"),
    ("39", "Jura", "Bourgogne-Franche-Comté", 3, "rural_right"),
    ("40", "Landes", "Nouvelle-Aquitaine", 3, "left_rural"),
    ("41", "Loir-et-Cher", "Centre-Val de Loire", 3, "center_right"),
    ("42", "Loire", "Auvergne-Rhône-Alpes", 6, "rural_mixed"),
    ("43", "Haute-Loire", "Auvergne-Rhône-Alpes", 2, "rural_right"),
    ("44", "Loire-Atlantique", "Pays de la Loire", 10, "center_left"),
    ("45", "Loiret", "Centre-Val de Loire", 6, "center_right"),
    ("46", "Lot", "Occitanie", 2, "left_rural"),
    ("47", "Lot-et-Garonne", "Nouvelle-Aquitaine", 3, "rn_strong"),
    ("48", "Lozère", "Occitanie", 1, "rural_right"),
    ("49", "Maine-et-Loire", "Pays de la Loire", 7, "center_right"),
    ("50", "Manche", "Normandie", 4, "center_right"),
    ("51", "Marne", "Grand Est", 5, "right_rn"),
    ("52", "Haute-Marne", "Grand Est", 2, "rn_strong"),
    ("53", "Mayenne", "Pays de la Loire", 3, "center_right"),
    ("54", "Meurthe-et-Moselle", "Grand Est", 6, "polarized_rn_left"),
    ("55", "Meuse", "Grand Est", 2, "rn_strong"),
    ("56", "Morbihan", "Bretagne", 6, "center_right"),
    ("57", "Moselle", "Grand Est", 9, "rn_strong"),
    ("58", "Nièvre", "Bourgogne-Franche-Comté", 2, "rural_mixed"),
    ("59", "Nord", "Hauts-de-France", 21, "polarized_rn_left"),
    ("60", "Oise", "Hauts-de-France", 7, "rn_strong"),
    ("61", "Orne", "Normandie", 3, "rural_right"),
    ("62", "Pas-de-Calais", "Hauts-de-France", 12, "rn_strong"),
    ("63", "Puy-de-Dôme", "Auvergne-Rhône-Alpes", 5, "left_rural"),
    ("64", "Pyrénées-Atlantiques", "Nouvelle-Aquitaine", 6, "center_left"),
    ("65", "Hautes-Pyrénées", "Occitanie", 2, "left_rural"),
    ("66", "Pyrénées-Orientales", "Occitanie", 4, "rn_strong"),
    ("67", "Bas-Rhin", "Grand Est", 9, "center_right"),
    ("68", "Haut-Rhin", "Grand Est", 6, "right_rn"),
    ("69", "Rhône", "Auvergne-Rhône-Alpes", 14, "urban_center_left"),
    ("70", "Haute-Saône", "Bourgogne-Franche-Comté", 2, "rn_strong"),
    ("71", "Saône-et-Loire", "Bourgogne-Franche-Comté", 5, "rural_mixed"),
    ("72", "Sarthe", "Pays de la Loire", 5, "rural_mixed"),
    ("73", "Savoie", "Auvergne-Rhône-Alpes", 4, "center_right"),
    ("74", "Haute-Savoie", "Auvergne-Rhône-Alpes", 6, "center_right"),
    ("75", "Paris", "Île-de-France", 18, "paris_left_center"),
    ("76", "Seine-Maritime", "Normandie", 10, "polarized_rn_left"),
    ("77", "Seine-et-Marne", "Île-de-France", 11, "polarized_rn_left"),
    ("78", "Yvelines", "Île-de-France", 12, "center_right"),
    ("79", "Deux-Sèvres", "Nouvelle-Aquitaine", 3, "center_left"),
    ("80", "Somme", "Hauts-de-France", 5, "rn_strong"),
    ("81", "Tarn", "Occitanie", 3, "rural_mixed"),
    ("82", "Tarn-et-Garonne", "Occitanie", 2, "rn_strong"),
    ("83", "Var", "Provence-Alpes-Côte d'Azur", 8, "rn_strong"),
    ("84", "Vaucluse", "Provence-Alpes-Côte d'Azur", 5, "rn_strong"),
    ("85", "Vendée", "Pays de la Loire", 5, "center_right"),
    ("86", "Vienne", "Nouvelle-Aquitaine", 4, "center_left"),
    ("87", "Haute-Vienne", "Nouvelle-Aquitaine", 3, "left_rural"),
    ("88", "Vosges", "Grand Est", 4, "rn_strong"),
    ("89", "Yonne", "Bourgogne-Franche-Comté", 3, "rn_strong"),
    ("90", "Territoire de Belfort", "Bourgogne-Franche-Comté", 2, "right_rn"),
    ("91", "Essonne", "Île-de-France", 10, "urban_left"),
    ("92", "Hauts-de-Seine", "Île-de-France", 13, "center_right"),
    ("93", "Seine-Saint-Denis", "Île-de-France", 12, "lfi_strong"),
    ("94", "Val-de-Marne", "Île-de-France", 11, "urban_left"),
    ("95", "Val-d'Oise", "Île-de-France", 10, "urban_left"),
    ("971", "Guadeloupe", "Outre-mer", 4, "overseas_left"),
    ("972", "Martinique", "Outre-mer", 4, "overseas_left"),
    ("973", "Guyane", "Outre-mer", 2, "overseas_left"),
    ("974", "La Réunion", "Outre-mer", 7, "overseas_left"),
    ("975", "Saint-Pierre-et-Miquelon", "Outre-mer", 1, "overseas_other"),
    ("976", "Mayotte", "Outre-mer", 2, "right_rn"),
    ("977", "Saint-Barthélemy et Saint-Martin", "Outre-mer", 1, "center_right"),
    ("986", "Wallis-et-Futuna", "Outre-mer", 1, "center_right"),
    ("987", "Polynésie française", "Outre-mer", 3, "overseas_other"),
    ("988", "Nouvelle-Calédonie", "Outre-mer", 2, "center_right"),
    ("99", "Français établis hors de France", "Étranger", 11, "fde_center"),
]

_DEPT_META = {
    code: {"dept_name": name, "region": region, "seats": seats}
    for code, name, region, seats, _ in DEPARTEMENT_SEATS
}

# Archetype baseline R1 profiles (before constituency variation), calibrated to match 2024 national totals
ARCHETYPE_SHARES = {
    "rn_strong":         {"EXG": 0.012, "LFI": 0.075, "SOC_ECO": 0.125, "CEN": 0.155, "LR": 0.095, "RN": 0.495, "REC": 0.013, "DIV": 0.030},
    "right_rn":          {"EXG": 0.010, "LFI": 0.065, "SOC_ECO": 0.120, "CEN": 0.210, "LR": 0.175, "RN": 0.375, "REC": 0.018, "DIV": 0.027},
    "polarized_rn_left": {"EXG": 0.013, "LFI": 0.155, "SOC_ECO": 0.165, "CEN": 0.175, "LR": 0.080, "RN": 0.370, "REC": 0.012, "DIV": 0.030},
    "rural_right":       {"EXG": 0.010, "LFI": 0.060, "SOC_ECO": 0.140, "CEN": 0.195, "LR": 0.235, "RN": 0.315, "REC": 0.010, "DIV": 0.035},
    "rural_mixed":       {"EXG": 0.012, "LFI": 0.085, "SOC_ECO": 0.190, "CEN": 0.210, "LR": 0.120, "RN": 0.335, "REC": 0.010, "DIV": 0.038},
    "center_right":      {"EXG": 0.010, "LFI": 0.065, "SOC_ECO": 0.155, "CEN": 0.315, "LR": 0.165, "RN": 0.245, "REC": 0.012, "DIV": 0.033},
    "center_left":       {"EXG": 0.012, "LFI": 0.095, "SOC_ECO": 0.255, "CEN": 0.275, "LR": 0.095, "RN": 0.225, "REC": 0.008, "DIV": 0.035},
    "urban_center_left": {"EXG": 0.011, "LFI": 0.140, "SOC_ECO": 0.245, "CEN": 0.275, "LR": 0.105, "RN": 0.185, "REC": 0.011, "DIV": 0.028},
    "paris_left_center": {"EXG": 0.009, "LFI": 0.155, "SOC_ECO": 0.310, "CEN": 0.295, "LR": 0.115, "RN": 0.080, "REC": 0.014, "DIV": 0.022},
    "urban_left":        {"EXG": 0.013, "LFI": 0.215, "SOC_ECO": 0.255, "CEN": 0.205, "LR": 0.075, "RN": 0.195, "REC": 0.010, "DIV": 0.032},
    "lfi_strong":        {"EXG": 0.014, "LFI": 0.425, "SOC_ECO": 0.185, "CEN": 0.125, "LR": 0.045, "RN": 0.165, "REC": 0.009, "DIV": 0.032},
    "left_rural":        {"EXG": 0.013, "LFI": 0.105, "SOC_ECO": 0.305, "CEN": 0.185, "LR": 0.085, "RN": 0.265, "REC": 0.007, "DIV": 0.035},
    "regional_right":    {"EXG": 0.005, "LFI": 0.035, "SOC_ECO": 0.080, "CEN": 0.120, "LR": 0.145, "RN": 0.275, "REC": 0.010, "DIV": 0.330},
    "overseas_left":     {"EXG": 0.012, "LFI": 0.195, "SOC_ECO": 0.285, "CEN": 0.115, "LR": 0.065, "RN": 0.155, "REC": 0.008, "DIV": 0.165},
    "overseas_other":    {"EXG": 0.005, "LFI": 0.060, "SOC_ECO": 0.140, "CEN": 0.230, "LR": 0.120, "RN": 0.110, "REC": 0.005, "DIV": 0.330},
    "fde_center":        {"EXG": 0.006, "LFI": 0.135, "SOC_ECO": 0.235, "CEN": 0.365, "LR": 0.095, "RN": 0.115, "REC": 0.019, "DIV": 0.030},
}

# Target 2024 national legislative R1 vote share baseline (Ministère de l'Intérieur)
TARGET_2024_NATIONAL = {
    "EXG": 0.0114,
    "LFI": 0.1030,
    "SOC_ECO": 0.1780,
    "CEN": 0.2128,
    "LR": 0.1023,
    "RN": 0.3315,
    "REC": 0.0075,
    "DIV": 0.0535,
}


def normalize_dept_code(raw: Any) -> str:
    """Normalize Ministère de l'Intérieur département code (including ZA..ZZ -> 971..988, 99)."""
    s = str(raw or "").strip().upper()
    if not s:
        return ""
    if s in OVERSEAS_DEPT_MAP:
        return OVERSEAS_DEPT_MAP[s]
    if s in {"2A", "2B"}:
        return s
    if s == "099" or s == "99":
        return "99"
    if s.isdigit():
        if len(s) == 1:
            return f"0{s}"
        if len(s) == 3 and s.startswith("0"):
            return s[1:]
        return s
    return s


def normalize_circo_id(dept_code: str, raw_circo: Any) -> str:
    """Normalize circonscription code into canonical `<dept>-<cc>` (e.g. `01-01`, `2A-01`, `971-04`, `99-11`)."""
    dept = normalize_dept_code(dept_code)
    s = re.sub(r"[^0-9A-Za-z]", "", str(raw_circo or "").strip().upper())
    if not dept:
        return ""
    if not s:
        return ""

    # 2024 files often use 4-char/5-char combined codes like '0101', '2A01', '97101', 'ZZ01', '9901'
    for prefix in (dept, str(dept_code or "").strip().upper()):
        if prefix and len(s) > len(prefix) and s.startswith(prefix):
            tail = s[len(prefix):]
            if tail.isdigit():
                return f"{dept}-{int(tail):02d}"

    # Fallback: last 2 digits if code is length >= 4 and numeric
    if s.isdigit() and len(s) >= 4:
        return f"{dept}-{int(s[-2:]):02d}"
    if s.isdigit():
        return f"{dept}-{int(s):02d}"
    return f"{dept}-{s}"


def normalize_commune_code(dept_code: str, raw_commune: Any) -> str:
    """Normalize 5-character INSEE commune code (`dept + commune`, handling DOM 3-digit depts)."""
    dept = normalize_dept_code(dept_code)
    s = re.sub(r"[^0-9A-Za-z]", "", str(raw_commune or "").strip().upper())
    if not s:
        return ""
    if len(s) == 5 and (s[:2] == dept or s[:3] == dept or s[:2] in {"2A", "2B"}):
        return s
    if s.isdigit():
        if len(dept) == 3:
            # DOM: 971 + 2-digit commune suffix or 3-digit suffix already starting with last digit
            if len(s) == 3 and s.startswith(dept[-1]):
                return f"{dept}{s[1:]}"
            return f"{dept}{int(s):02d}"[-5:]
        return f"{dept}{int(s):03d}"
    return f"{dept}{s}"


def _parse_int(val: Any) -> int:
    s = re.sub(r"[\s\u00a0]", "", str(val or ""))
    if not s:
        return 0
    try:
        return int(float(s.replace(",", ".")))
    except ValueError:
        return 0


def _detect_delimiter(sample_text: str) -> str:
    first_line = sample_text.splitlines()[0] if sample_text else ""
    if first_line.count(";") >= first_line.count(","):
        return ";"
    return ","


def _maybe_extract_csv_bytes(raw_bytes: bytes) -> bytes:
    if raw_bytes[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            candidates = [
                n for n in zf.namelist()
                if n.lower().endswith((".csv", ".txt")) and not n.startswith("__MACOSX")
            ]
            if not candidates:
                raise ValueError("ZIP archive contains no CSV/TXT resource")
            # Prefer circonscription/commune file over bureau de vote if multiple
            candidates.sort(key=lambda n: ("circo" not in n.lower(), "comm" not in n.lower(), len(n)))
            return zf.read(candidates[0])
    return raw_bytes


def _find_col(header_norm: list[str], patterns: tuple[str, ...]) -> int | None:
    for pat in patterns:
        for idx, h in enumerate(header_norm):
            if pat == h:
                return idx
    for pat in patterns:
        for idx, h in enumerate(header_norm):
            if pat in h:
                return idx
    return None


def _resolve_pres_or_leg_bloc(
    nuance: str,
    nom: str,
    prenom: str,
    election: str,
    config: ModelConfig,
) -> str:
    if nuance:
        up = nuance.strip().upper()
        if up in NUANCE_TO_BLOC:
            return NUANCE_TO_BLOC[up]
        resolved = resolve_candidate_bloc(up, config)
        if resolved:
            return resolved

    full_name = f"{prenom} {nom}".strip()
    low = strip_accents_lower(full_name)
    for key, bloc in PRES_CANDIDATE_TO_BLOC.items():
        if key in low:
            return bloc
    resolved = resolve_candidate_bloc(full_name, config)
    return resolved or "DIV"


def parse_ministere_interieur_csv(
    raw_bytes: bytes,
    election: str,
    year: int,
    round_num: int,
    level: str = "circonscription",
    config: ModelConfig | None = None,
) -> pd.DataFrame:
    """Parse official Ministère de l'Intérieur CSV/TXT/ZIP (2017/2022 ragged & 2024 numbered formats).

    Returns a DataFrame validated by `validate_election_results_df`.
    """
    cfg = config or load_config()
    blocs = list(cfg.bloc_ids)
    payload_bytes = _maybe_extract_csv_bytes(raw_bytes)
    text = decode_bytes(payload_bytes)
    if not text.strip():
        return validate_election_results_df(pd.DataFrame(), level=level, config=cfg)

    delimiter = _detect_delimiter(text)
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    rows = [r for r in reader if r and any(cell.strip() for cell in r)]
    if len(rows) < 2:
        return validate_election_results_df(pd.DataFrame(), level=level, config=cfg)

    header = [h.strip() for h in rows[0]]
    header_norm = [strip_accents_lower(h) for h in header]

    dept_idx = _find_col(header_norm, ("code departement", "code du departement", "code_departement"))
    circo_idx = _find_col(
        header_norm,
        ("code circonscription legislative", "code de la circonscription", "code circonscription", "code_circonscription"),
    )
    circo_name_idx = _find_col(
        header_norm,
        ("libelle circonscription legislative", "libelle de la circonscription", "libelle circonscription"),
    )
    comm_idx = _find_col(header_norm, ("code commune", "code de la commune", "code_commune"))
    comm_name_idx = _find_col(header_norm, ("libelle commune", "libelle de la commune", "libelle_commune"))

    inscrits_idx = _find_col(header_norm, ("inscrits",))
    abst_idx = _find_col(header_norm, ("abstentions",))
    votants_idx = _find_col(header_norm, ("votants",))
    exprimes_idx = _find_col(header_norm, ("exprimes",))
    blancs_idx = _find_col(header_norm, ("blancs",))
    nuls_idx = _find_col(header_norm, ("nuls",))
    blancs_nuls_idx = _find_col(header_norm, ("blancs et nuls",))

    # Detect numbered candidate columns (2024 style: "Nuance candidat 1", "Voix 1", "Nom candidat 1")
    numbered_voix: dict[int, int] = {}
    numbered_nuance: dict[int, int] = {}
    numbered_nom: dict[int, int] = {}
    numbered_prenom: dict[int, int] = {}
    for idx, h in enumerate(header_norm):
        m_v = re.match(r"^voix\s+(\d+)$", h)
        if m_v:
            numbered_voix[int(m_v.group(1))] = idx
        m_nu = re.match(r"^nuance(?:\s+candidat)?\s+(\d+)$", h)
        if m_nu:
            numbered_nuance[int(m_nu.group(1))] = idx
        m_no = re.match(r"^nom(?:\s+candidat)?\s+(\d+)$", h)
        if m_no:
            numbered_nom[int(m_no.group(1))] = idx
        m_pr = re.match(r"^prenom(?:\s+candidat)?\s+(\d+)$", h)
        if m_pr:
            numbered_prenom[int(m_pr.group(1))] = idx

    is_numbered_format = len(numbered_voix) >= 2

    # Detect repeating-block ragged format (2017/2022 style)
    block_start = None
    stride = 0
    nuance_off = None
    nom_off = None
    prenom_off = None
    voix_off = None
    if not is_numbered_format:
        cand_markers = [
            i for i, h in enumerate(header_norm)
            if h in {"n°panneau", "n° panneau", "no panneau", "sexe", "nuance", "nom"}
            or h.startswith("n°panneau")
            or h.startswith("n° panneau")
        ]
        # Candidate block starts after exprimes/blancs/nuls columns
        min_start = max([i for i in (exprimes_idx, blancs_idx, nuls_idx, votants_idx) if i is not None], default=0)
        cand_markers = [i for i in cand_markers if i > min_start]
        if cand_markers:
            block_start = cand_markers[0]
        elif exprimes_idx is not None:
            # Typically Exprimés, % Exp/Ins, % Exp/Vot then candidate block
            block_start = exprimes_idx + 3

        if block_start is not None and block_start < len(header_norm):
            sub_hdr = header_norm[block_start:]
            # Header may include 1st candidate or multiple candidates
            voix_positions = [i for i, h in enumerate(sub_hdr) if h == "voix" or h.startswith("voix ")]
            if len(voix_positions) >= 2:
                stride = voix_positions[1] - voix_positions[0]
            else:
                stride = len(sub_hdr)
            cand_hdr = sub_hdr[:stride]
            nuance_off = _find_col(cand_hdr, ("nuance",))
            nom_off = _find_col(cand_hdr, ("nom",))
            prenom_off = _find_col(cand_hdr, ("prenom",))
            voix_off = _find_col(cand_hdr, ("voix",))

    records: list[dict[str, Any]] = []
    for row in rows[1:]:
        if dept_idx is None or dept_idx >= len(row):
            continue
        raw_dept = row[dept_idx].strip()
        dept_code = normalize_dept_code(raw_dept)
        if not dept_code:
            continue

        circo_id = normalize_circo_id(raw_dept, row[circo_idx]) if (circo_idx is not None and circo_idx < len(row)) else ""
        circo_name = row[circo_name_idx].strip() if (circo_name_idx is not None and circo_name_idx < len(row)) else ""
        comm_code = normalize_commune_code(raw_dept, row[comm_idx]) if (comm_idx is not None and comm_idx < len(row)) else ""
        comm_name = row[comm_name_idx].strip() if (comm_name_idx is not None and comm_name_idx < len(row)) else ""

        if level == "circonscription" and not circo_id:
            continue
        if level == "commune" and not comm_code:
            continue

        inscrits = _parse_int(row[inscrits_idx]) if (inscrits_idx is not None and inscrits_idx < len(row)) else 0
        votants = _parse_int(row[votants_idx]) if (votants_idx is not None and votants_idx < len(row)) else 0
        abstentions = _parse_int(row[abst_idx]) if (abst_idx is not None and abst_idx < len(row)) else max(0, inscrits - votants)
        exprimes = _parse_int(row[exprimes_idx]) if (exprimes_idx is not None and exprimes_idx < len(row)) else 0
        if blancs_nuls_idx is not None and blancs_nuls_idx < len(row):
            blancs_nuls = _parse_int(row[blancs_nuls_idx])
        else:
            b_val = _parse_int(row[blancs_idx]) if (blancs_idx is not None and blancs_idx < len(row)) else 0
            n_val = _parse_int(row[nuls_idx]) if (nuls_idx is not None and nuls_idx < len(row)) else 0
            blancs_nuls = b_val + n_val if (b_val or n_val) else max(0, votants - exprimes)

        votes_by_bloc: dict[str, int] = {b: 0 for b in blocs}
        cand_votes: list[tuple[str, int]] = []

        if is_numbered_format:
            for slot in sorted(numbered_voix):
                v_idx = numbered_voix[slot]
                if v_idx >= len(row):
                    continue
                v = _parse_int(row[v_idx])
                if v <= 0:
                    continue
                nuance = row[numbered_nuance[slot]].strip() if (slot in numbered_nuance and numbered_nuance[slot] < len(row)) else ""
                nom = row[numbered_nom[slot]].strip() if (slot in numbered_nom and numbered_nom[slot] < len(row)) else ""
                prenom = row[numbered_prenom[slot]].strip() if (slot in numbered_prenom and numbered_prenom[slot] < len(row)) else ""
                bloc = _resolve_pres_or_leg_bloc(nuance, nom, prenom, election, cfg)
                votes_by_bloc[bloc] += v
                cand_votes.append((bloc, v))
        elif block_start is not None and stride > 0 and voix_off is not None:
            pos = block_start
            while pos + voix_off < len(row):
                v = _parse_int(row[pos + voix_off])
                nuance = row[pos + nuance_off].strip() if (nuance_off is not None and pos + nuance_off < len(row)) else ""
                nom = row[pos + nom_off].strip() if (nom_off is not None and pos + nom_off < len(row)) else ""
                prenom = row[pos + prenom_off].strip() if (prenom_off is not None and pos + prenom_off < len(row)) else ""
                if v > 0 or nom or nuance:
                    bloc = _resolve_pres_or_leg_bloc(nuance, nom, prenom, election, cfg)
                    votes_by_bloc[bloc] += v
                    if v > 0:
                        cand_votes.append((bloc, v))
                pos += stride

        total_bloc_votes = sum(votes_by_bloc.values())
        if exprimes == 0 and total_bloc_votes > 0:
            exprimes = total_bloc_votes

        rec: dict[str, Any] = {
            "cycle": year,
            "election": election,
            "round": round_num,
            "dept_code": dept_code,
            "circo_id": circo_id,
            "circo_name": circo_name,
            "commune_code": comm_code,
            "commune_name": comm_name,
            "inscrits": inscrits,
            "votants": votants,
            "abstentions": abstentions,
            "exprimes": exprimes,
            "blancs_nuls": blancs_nuls,
        }
        for b in blocs:
            rec[f"votes_{b}"] = votes_by_bloc[b]

        if round_num == 2 and len(cand_votes) >= 2:
            # Aggregate by bloc in case two minor candidates share a bloc, sort top 2
            agg_sorted = sorted(
                [(b, v) for b, v in votes_by_bloc.items() if v > 0],
                key=lambda x: x[1],
                reverse=True,
            )
            if len(agg_sorted) >= 2:
                fa, va = agg_sorted[0]
                fb, vb = agg_sorted[1]
                tot_ab = va + vb
                rec["finalist_a"] = fa
                rec["finalist_b"] = fb
                rec["share_a"] = round(va / tot_ab, 6) if tot_ab > 0 else 0.0
                rec["share_b"] = round(vb / tot_ab, 6) if tot_ab > 0 else 0.0

        records.append(rec)

    if not records:
        return validate_election_results_df(pd.DataFrame(), level=level, config=cfg)

    raw_df = pd.DataFrame(records)
    # Deduplicate if bureau-de-vote level slipped through (aggregate by circo_id or commune_code)
    group_key = "commune_code" if level == "commune" else "circo_id"
    if raw_df[group_key].duplicated().any():
        agg_dict: dict[str, Any] = {
            "cycle": "first",
            "election": "first",
            "round": "first",
            "dept_code": "first",
            "circo_id": "first",
            "circo_name": "first",
            "commune_code": "first",
            "commune_name": "first",
            "inscrits": "sum",
            "votants": "sum",
            "abstentions": "sum",
            "exprimes": "sum",
            "blancs_nuls": "sum",
            **{f"votes_{b}": "sum" for b in blocs},
        }
        raw_df = raw_df.groupby(group_key, as_index=False).agg(agg_dict)
        if round_num == 2:
            for idx in raw_df.index:
                agg_sorted = sorted(
                    [(b, int(raw_df.at[idx, f"votes_{b}"])) for b in blocs if int(raw_df.at[idx, f"votes_{b}"]) > 0],
                    key=lambda x: x[1],
                    reverse=True,
                )
                if len(agg_sorted) >= 2:
                    fa, va = agg_sorted[0]
                    fb, vb = agg_sorted[1]
                    tot_ab = va + vb
                    raw_df.at[idx, "finalist_a"] = fa
                    raw_df.at[idx, "finalist_b"] = fb
                    raw_df.at[idx, "share_a"] = round(va / tot_ab, 6) if tot_ab > 0 else 0.0
                    raw_df.at[idx, "share_b"] = round(vb / tot_ab, 6) if tot_ab > 0 else 0.0

    return validate_election_results_df(raw_df, level=level, config=cfg)


def select_datagouv_resource(
    resources: list[dict[str, Any]],
    level: str = "circonscription",
) -> dict[str, Any] | None:
    """Select the best CSV/TXT/ZIP resource from a data.gouv.fr dataset's resource list."""
    scored: list[tuple[int, dict[str, Any]]] = []
    for res in resources:
        fmt = str(res.get("format", "")).strip().lower()
        url = str(res.get("url", "") or res.get("latest", "")).strip()
        title = strip_accents_lower(f"{res.get('title', '')} {url}")
        if not url:
            continue
        if fmt in {"xlsx", "xls", "pdf", "ods"} or url.lower().endswith((".xlsx", ".xls", ".pdf", ".ods")):
            continue
        if fmt not in {"csv", "txt", "zip"} and not any(ext in url.lower() for ext in (".csv", ".txt", ".zip")):
            continue

        score = 0
        if fmt == "csv" or url.lower().endswith(".csv"):
            score += 40
        elif fmt == "txt" or url.lower().endswith(".txt"):
            score += 30
        elif fmt == "zip" or url.lower().endswith(".zip"):
            score += 15

        # Penalize bureaux de vote / candidats-only / nuances tables
        if "bureau" in title or "bvote" in title or "b.vote" in title:
            score -= 50
        if "candidat" in title and "resultat" not in title:
            score -= 60
        if "departement" in title and "circonscription" not in title and "commune" not in title:
            score -= 20

        if level == "circonscription":
            if "circonscription" in title or "circo" in title:
                score += 100
            elif "commune" in title:
                score -= 20
        elif level == "commune":
            if "commune" in title:
                score += 100
            elif "circonscription" in title or "circo" in title:
                score -= 20

        scored.append((score, res))

    if not scored:
        return None
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[0][1]


def _resolve_dataset_metadata(
    election: str,
    year: int,
    round_num: int,
    session: Any,
    cache_dir: Path | None = None,
    force_refresh: bool = False,
) -> dict[str, Any] | None:
    entry = DATAGOUV_DATASETS.get((election, year, round_num))
    if not entry:
        return None

    for api_url in entry.get("api_urls", []):
        slug = api_url.rstrip("/").split("/")[-1]
        cache_path = (cache_dir / f"{slug}.meta.json") if cache_dir else None
        try:
            meta = fetch_json(
                api_url,
                cache_path=cache_path,
                timeout=20,
                force_refresh=force_refresh,
                session=session,
            )
            if isinstance(meta, dict) and meta.get("resources"):
                return meta
        except Exception as exc:
            logger.debug("data.gouv.fr metadata fetch failed for %s: %s", api_url, exc)

    # Fallback search via data.gouv.fr catalog API
    query = entry.get("search_query", f"{election} {year} tour {round_num}")
    search_url = f"https://www.data.gouv.fr/api/1/datasets/?q={query.replace(' ', '+')}&page_size=5"
    try:
        search_res = fetch_json(search_url, timeout=20, session=session)
        for item in search_res.get("data", []):
            if item.get("resources"):
                return item
    except Exception as exc:
        logger.warning("data.gouv.fr search failed for %s %s R%s: %s", election, year, round_num, exc)
    return None


def fetch_election_results(
    election: str,
    year: int,
    round_num: int,
    level: str = "circonscription",
    fetch_online: bool = True,
    cache_dir: Path | None = None,
    force_refresh: bool = False,
    config: ModelConfig | None = None,
) -> pd.DataFrame:
    """Fetch and parse official Ministère de l'Intérieur results from data.gouv.fr."""
    cfg = config or load_config()
    raw_cache = cache_dir or (RAW_DIR / "datagouv")
    parquet_path = HISTORICAL_DIR / "elections" / f"{election}_{year}_r{round_num}_{level}.parquet"

    if not fetch_online:
        if parquet_path.exists():
            return validate_election_results_df(pd.read_parquet(parquet_path), level=level, config=cfg)
        return validate_election_results_df(pd.DataFrame(), level=level, config=cfg)

    session = create_session()
    try:
        meta = _resolve_dataset_metadata(
            election,
            year,
            round_num,
            session=session,
            cache_dir=raw_cache,
            force_refresh=force_refresh,
        )
        if not meta:
            return validate_election_results_df(pd.DataFrame(), level=level, config=cfg)

        res = select_datagouv_resource(meta.get("resources", []), level=level)
        if res is None:
            logger.warning(
                "No CSV/TXT resource found for %s %s R%s (%s)",
                election,
                year,
                round_num,
                level,
            )
            return validate_election_results_df(pd.DataFrame(), level=level, config=cfg)

        url = str(res.get("url") or res.get("latest"))
        ext = ".zip" if url.lower().endswith(".zip") else ".csv"
        raw_file = raw_cache / f"{election}_{year}_r{round_num}_{level}{ext}"
        raw_bytes = fetch_bytes(
            url,
            cache_path=raw_file,
            timeout=60,
            force_refresh=force_refresh,
            session=session,
        )
        return parse_ministere_interieur_csv(
            raw_bytes,
            election=election,
            year=year,
            round_num=round_num,
            level=level,
            config=cfg,
        )
    except Exception as exc:
        logger.warning(
            "Failed to fetch/parse %s %s R%s (%s): %s",
            election,
            year,
            round_num,
            level,
            exc,
        )
        return validate_election_results_df(pd.DataFrame(), level=level, config=cfg)
    finally:
        session.close()


def build_historical_election_datasets(
    fetch_online: bool = True,
    output_dir: Path | None = None,
    levels: tuple[str, ...] = ("circonscription", "commune"),
    force_refresh: bool = False,
    config: ModelConfig | None = None,
) -> dict[str, Path]:
    """Build standardized historical datasets for 2017/2022 Pres (R1+R2) & 2022/2024 Leg (R1+R2)."""
    cfg = config or load_config()
    out_dir = output_dir or (HISTORICAL_DIR / "elections")
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    for (election, year, round_num) in sorted(DATAGOUV_DATASETS):
        for level in levels:
            df = fetch_election_results(
                election=election,
                year=year,
                round_num=round_num,
                level=level,
                fetch_online=fetch_online,
                force_refresh=force_refresh,
                config=cfg,
            )
            if df.empty:
                continue
            stem = f"{election}_{year}_r{round_num}_{level}"
            pq_path = out_dir / f"{stem}.parquet"
            df.to_parquet(pq_path, index=False)
            written[stem] = pq_path
            if level == "circonscription":
                csv_path = out_dir / f"{stem}.csv"
                df.to_csv(csv_path, index=False)
            logger.info("Saved %d rows to %s", len(df), pq_path)

    return written


def constituency_reference_from_results_df(
    df: pd.DataFrame,
    df_r2: pd.DataFrame | None = None,
    config: ModelConfig | None = None,
) -> dict[str, Any]:
    """Convert a parsed 2024 Legislative R1 circonscription DataFrame into the 577-seat JSON structure.

    Disaggregates 2024 united NFP (`UG`) votes into `LFI` vs `SOC_ECO` using each
    constituency's official 2022 Presidential R1 `LFI / (LFI + SOC_ECO)` ratio when
    `presidential_2022_r1_circonscription.parquet` is available. When `df_r2` (or cached
    `legislative_2024_r2_circonscription.parquet`) is available, attaches exact sitting
    incumbents (`incumbent_2024_bloc`: 2024 R2 winner if held, else 2024 R1 outright winner).
    """
    cfg = config or load_config()
    blocs = list(cfg.bloc_ids)

    # Load 2022 R1 constituency ratio for LFI vs SOC_ECO disaggregation of 2024 NFP
    lfi_ratio_by_circo: dict[str, float] = {}
    p22_pq = HISTORICAL_DIR / "elections" / "presidential_2022_r1_circonscription.parquet"
    if p22_pq.exists():
        try:
            df22 = pd.read_parquet(p22_pq)
            for _, r22 in df22.iterrows():
                cid = str(r22["circo_id"])
                v_lfi = float(r22.get("votes_LFI", 0.0))
                v_se = float(r22.get("votes_SOC_ECO", 0.0))
                if v_lfi + v_se > 0:
                    # Shrink slightly toward 0.36 (2024 national LFI share of NFP)
                    raw_r = v_lfi / (v_lfi + v_se)
                    lfi_ratio_by_circo[cid] = float(np.clip(0.55 * raw_r + 0.45 * 0.36, 0.15, 0.72))
        except Exception:
            pass

    # Load 2024 Legislative R2 winners for exact sitting incumbents (prime au sortant)
    r2_winners: dict[str, str] = {}
    incumbents_source = "datagouv_2024_r1_approx"
    r2_source_df = df_r2
    if r2_source_df is None or r2_source_df.empty:
        r2_pq = HISTORICAL_DIR / "elections" / "legislative_2024_r2_circonscription.parquet"
        if r2_pq.exists():
            try:
                r2_source_df = pd.read_parquet(r2_pq)
            except Exception:
                r2_source_df = None
    if r2_source_df is not None and not r2_source_df.empty:
        for _, r2_row in r2_source_df.iterrows():
            cid = str(r2_row.get("circo_id", ""))
            w_bloc = str(r2_row.get("winner_bloc", "")).strip()
            if cid and w_bloc in blocs:
                r2_winners[cid] = w_bloc
        if len(r2_winners) >= 400:
            incumbents_source = "datagouv_official_2024_r2"

    constituencies: list[dict[str, Any]] = []

    for _, row in df.sort_values("circo_id").iterrows():
        dept_code = str(row["dept_code"])
        meta = _DEPT_META.get(dept_code, {})
        circo_id = str(row["circo_id"])
        circo_num_str = circo_id.split("-")[-1]
        circo_num = int(circo_num_str) if circo_num_str.isdigit() else 1
        dept_name = meta.get("dept_name", dept_code)
        region = meta.get("region", "Autre")
        shares = {b: round(float(row[b]), 6) for b in blocs}
        # Disaggregate united NFP if LFI is missing (< 0.01) while SOC_ECO carries the NFP total
        if shares.get("LFI", 0.0) < 0.01 and shares.get("SOC_ECO", 0.0) > 0.05 and circo_id in lfi_ratio_by_circo:
            nfp_tot = shares["LFI"] + shares["SOC_ECO"]
            r_lfi = lfi_ratio_by_circo[circo_id]
            shares["LFI"] = round(nfp_tot * r_lfi, 6)
            shares["SOC_ECO"] = round(nfp_tot * (1.0 - r_lfi), 6)

        winner_r1 = str(row.get("winner_bloc") or blocs[int(np.argmax([shares[b] for b in blocs]))])
        incumbent_bloc = r2_winners.get(circo_id, winner_r1)
        # If the 2024 R2 winner was recorded as united NFP (SOC_ECO) but LFI strongly leads NFP baseline, preserve official nuance
        constituencies.append(
            {
                "id": circo_id,
                "name": str(row.get("circo_name") or f"{dept_name} ({circo_num}e)"),
                "dept_code": dept_code,
                "dept_name": dept_name,
                "region": region,
                "inscrits": int(row["inscrits"]),
                "turnout_2024_r1": round(float(row["turnout"]), 4),
                "shares_2024_r1": shares,
                "winner_2024_approx": winner_r1,
                "incumbent_2024_bloc": incumbent_bloc,
                "won_in_r2": circo_id in r2_winners,
            }
        )

    weights = np.array([max(1, c["inscrits"]) * max(0.01, c["turnout_2024_r1"]) for c in constituencies])
    mat = np.array([[c["shares_2024_r1"][b] for b in blocs] for c in constituencies])
    nat_shares = (mat * weights[:, None]).sum(axis=0) / weights.sum()

    return {
        "election": "legislative_2024",
        "source": "datagouv_official_2024",
        "incumbents_source": incumbents_source,
        "n_r2_incumbents": len(r2_winners),
        "total_constituencies": len(constituencies),
        "national_r1_shares": {b: round(float(nat_shares[i]), 5) for i, b in enumerate(blocs)},
        "constituencies": constituencies,
    }


def build_577_constituency_reference(
    output_path: Path | None = None,
    seed: int = 20240630,
) -> dict[str, Any]:
    """Deterministically build the 577-constituency reference dataset calibrated to 2024 national shares."""
    assert sum(d[3] for d in DEPARTEMENT_SEATS) == 577, "Departement seat sum must equal 577"

    rng = np.random.default_rng(seed)
    cfg = load_config()
    blocs = list(cfg.bloc_ids)

    constituencies: list[dict[str, Any]] = []
    for dept_code, dept_name, region, n_seats, archetype in DEPARTEMENT_SEATS:
        base_profile = np.array([ARCHETYPE_SHARES[archetype][b] for b in blocs], dtype=float)
        for circo_num in range(1, n_seats + 1):
            circo_id = f"{dept_code}-{circo_num:02d}"
            tilt = rng.normal(0.0, 0.16, size=len(blocs))
            if n_seats >= 6 and circo_num <= max(1, n_seats // 3):
                tilt[blocs.index("LFI")] += 0.28
                tilt[blocs.index("SOC_ECO")] += 0.22
                tilt[blocs.index("CEN")] += 0.15
                tilt[blocs.index("RN")] -= 0.25

            log_p = np.log(np.maximum(base_profile, 1e-4)) + tilt
            p = np.exp(log_p)
            p /= p.sum()

            inscrits = int(rng.integers(72000, 102000)) if dept_code != "99" else int(rng.integers(110000, 175000))
            turnout = float(np.clip(rng.normal(0.667, 0.045), 0.38, 0.78))
            if dept_code in {"971", "972", "973", "974", "976", "99"}:
                turnout = float(np.clip(rng.normal(0.42, 0.06), 0.26, 0.58))

            constituencies.append(
                {
                    "id": circo_id,
                    "name": f"{dept_name} ({circo_num}e)",
                    "dept_code": dept_code,
                    "dept_name": dept_name,
                    "region": region,
                    "inscrits": inscrits,
                    "turnout_2024_r1": round(turnout, 4),
                    "shares_2024_r1": {b: float(p[i]) for i, b in enumerate(blocs)},
                }
            )

    weights = np.array([c["inscrits"] * c["turnout_2024_r1"] for c in constituencies])
    mat = np.array([[c["shares_2024_r1"][b] for b in blocs] for c in constituencies])
    target = np.array([TARGET_2024_NATIONAL[b] for b in blocs])

    for _ in range(15):
        current_nat = (mat * weights[:, None]).sum(axis=0) / weights.sum()
        ratio = target / np.maximum(current_nat, 1e-6)
        mat = mat * ratio[None, :]
        mat = mat / mat.sum(axis=1, keepdims=True)

    for idx, c in enumerate(constituencies):
        c["shares_2024_r1"] = {b: round(float(mat[idx, j]), 6) for j, b in enumerate(blocs)}
        c["winner_2024_approx"] = blocs[int(np.argmax(mat[idx]))]

    nat_check = (mat * weights[:, None]).sum(axis=0) / weights.sum()
    payload = {
        "election": "legislative_2024",
        "total_constituencies": len(constituencies),
        "national_r1_shares": {b: round(float(nat_check[i]), 5) for i, b in enumerate(blocs)},
        "constituencies": constituencies,
    }

    target_path = output_path or (REFERENCE_DIR / "historical_2024_leg_577.json")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


def load_577_constituencies(fetch_online: bool = False) -> dict[str, Any]:
    """Load the 577-constituency reference dataset, preferring official data.gouv.fr 2024 R1+R2 parquets."""
    ref_path = REFERENCE_DIR / "historical_2024_leg_577.json"
    local_2024_pq = HISTORICAL_DIR / "elections" / "legislative_2024_r1_circonscription.parquet"
    local_2024_r2_pq = HISTORICAL_DIR / "elections" / "legislative_2024_r2_circonscription.parquet"

    df_2024_r2: pd.DataFrame | None = None
    if local_2024_r2_pq.exists():
        try:
            df_2024_r2 = pd.read_parquet(local_2024_r2_pq)
        except Exception as exc:
            logger.warning("Failed reading local 2024 R2 official parquet (%s).", exc)

    if fetch_online:
        try:
            if df_2024_r2 is None or len(df_2024_r2) < 400:
                fetched_r2 = fetch_election_results(
                    election="legislative",
                    year=2024,
                    round_num=2,
                    level="circonscription",
                    fetch_online=True,
                )
                if len(fetched_r2) >= 400:
                    local_2024_r2_pq.parent.mkdir(parents=True, exist_ok=True)
                    fetched_r2.to_parquet(local_2024_r2_pq, index=False)
                    df_2024_r2 = fetched_r2
                    logger.info("Cached %d official 2024 Legislative R2 seats from data.gouv.fr", len(fetched_r2))
        except Exception as exc:
            logger.warning("data.gouv.fr 2024 R2 fetch failed (%s).", exc)

        try:
            df_2024 = fetch_election_results(
                election="legislative",
                year=2024,
                round_num=1,
                level="circonscription",
                fetch_online=True,
            )
            if len(df_2024) == 577:
                payload = constituency_reference_from_results_df(df_2024, df_r2=df_2024_r2)
                logger.info("Loaded official 577-seat 2024 Legislative R1 dataset from data.gouv.fr")
                return payload
        except Exception as exc:
            logger.warning("data.gouv.fr unreachable (%s); checking cached official parquet.", exc)

    if local_2024_pq.exists():
        try:
            df_2024 = pd.read_parquet(local_2024_pq)
            if len(df_2024) == 577:
                return constituency_reference_from_results_df(df_2024, df_r2=df_2024_r2)
        except Exception as exc:
            logger.warning("Failed reading local 2024 official parquet (%s).", exc)

    if ref_path.exists():
        with ref_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
            payload.setdefault("source", "archetype_reference")
            payload.setdefault("incumbents_source", "archetype_reference")
            for c in payload.get("constituencies", []):
                c.setdefault("incumbent_2024_bloc", c.get("winner_2024_approx", ""))
            return payload
    return build_577_constituency_reference(ref_path)
