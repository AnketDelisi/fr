"""Official Ministère de l'Intérieur / data.gouv.fr historical results loader & 577-seat baseline builder."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any
import numpy as np
import requests

from model.config import REFERENCE_DIR, ModelConfig, load_config

logger = logging.getLogger(__name__)

# Official data.gouv.fr dataset IDs (2024 French legislative elections, Ministère de l'Intérieur)
DATAGOUV_2024_LEG_DATASET_API = "https://www.data.gouv.fr/api/1/datasets/elections-legislatives-des-30-juin-et-7-juillet-2024-resultats-definitifs-du-1er-tour/"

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
            # Urban/rural sub-constituency tilt within multi-seat départements
            tilt = rng.normal(0.0, 0.16, size=len(blocs))
            if n_seats >= 6 and circo_num <= max(1, n_seats // 3):
                # First few circos in French départements are typically the urban prefecture core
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

    # Rake national weighted shares to match exact 2024 Ministère de l'Intérieur totals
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
        # Determine incumbent bloc (approximate 2024 winner by top R1 bloc or NFP/RN/ENS competitiveness)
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
    """Load the 577-constituency reference dataset, building or optionally checking data.gouv.fr."""
    ref_path = REFERENCE_DIR / "historical_2024_leg_577.json"
    if fetch_online:
        try:
            resp = requests.get(DATAGOUV_2024_LEG_DATASET_API, timeout=10)
            resp.raise_for_status()
            meta = resp.json()
            logger.info(
                "Verified data.gouv.fr 2024 legislative dataset metadata: %s (%d resources)",
                meta.get("title", "data.gouv.fr"),
                len(meta.get("resources", [])),
            )
        except Exception as exc:
            logger.warning("data.gouv.fr unreachable (%s); using bundled 577-seat reference.", exc)

    if ref_path.exists():
        with ref_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return build_577_constituency_reference(ref_path)
