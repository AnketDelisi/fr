"""Offline tests for Ministère de l'Intérieur / data.gouv.fr historical parsers."""

from __future__ import annotations

import pandas as pd

from model.config import load_config
from model.ingest.datagouv import (
    constituency_reference_from_results_df,
    normalize_circo_id,
    normalize_commune_code,
    normalize_dept_code,
    parse_ministere_interieur_csv,
    select_datagouv_resource,
)


def test_overseas_and_circo_code_normalization():
    assert normalize_dept_code("1") == "01"
    assert normalize_dept_code("ZA") == "971"
    assert normalize_dept_code("ZZ") == "99"
    assert normalize_circo_id("01", "0101") == "01-01"
    assert normalize_circo_id("2A", "2A02") == "2A-02"
    assert normalize_circo_id("ZA", "1") == "971-01"
    assert normalize_commune_code("01", "004") == "01004"
    assert normalize_commune_code("ZA", "101") == "97101"


def test_parse_2024_numbered_legislative_circonscription_csv():
    cfg = load_config()
    csv_text = (
        "Code département;Libellé département;Code circonscription législative;Libellé circonscription législative;"
        "Inscrits;Votants;Abstentions;Exprimés;Blancs;Nuls;"
        "Nuance candidat 1;Nom candidat 1;Prénom candidat 1;Voix 1;"
        "Nuance candidat 2;Nom candidat 2;Prénom candidat 2;Voix 2;"
        "Nuance candidat 3;Nom candidat 3;Prénom candidat 3;Voix 3\n"
        "01;Ain;0101;1ère circonscription;85000;57000;28000;55500;1000;500;"
        "RN;MAITRE;Christophe;22000;UG;DUPONT;Claire;18500;ENS;MARTIN;Paul;15000\n"
        "ZA;Guadeloupe;97101;1ère circonscription;75000;30000;45000;28500;1000;500;"
        "DVG;SERVA;Olivier;16000;RN;JEAN;Marc;7500;DVD;ROUX;Luc;5000\n"
    )
    df = parse_ministere_interieur_csv(
        csv_text.encode("utf-8"),
        election="legislative",
        year=2024,
        round_num=1,
        level="circonscription",
        config=cfg,
    )
    assert len(df) == 2
    assert list(df["circo_id"]) == ["01-01", "971-01"]
    row0 = df[df["circo_id"] == "01-01"].iloc[0]
    assert row0["winner_bloc"] == "RN"
    assert abs(row0[list(cfg.bloc_ids)].sum() - 1.0) < 1e-5
    assert row0["votes_RN"] == 22000
    assert row0["votes_SOC_ECO"] == 18500
    assert row0["votes_CEN"] == 15000

    ref = constituency_reference_from_results_df(df, config=cfg)
    assert ref["total_constituencies"] == 2
    assert abs(sum(ref["national_r1_shares"].values()) - 1.0) < 1e-4


def test_parse_2017_2022_ragged_presidential_r2_commune_csv():
    cfg = load_config()
    # Mimics Ministère de l'Intérieur ragged cp1252 format where header only defines candidate #1
    csv_text = (
        "Code du département;Libellé du département;Code de la commune;Libellé de la commune;"
        "Code de la circonscription;Inscrits;Abstentions;Votants;Blancs;Nuls;Exprimés;"
        "Sexe;Nom;Prénom;Voix;% Voix/Ins;% Voix/Exp\n"
        "75;Paris;056;Paris;01;100000;20000;80000;3000;1000;76000;"
        "M;MACRON;Emmanuel;60800;60,80;80,00;F;LE PEN;Marine;15200;15,20;20,00\n"
        "62;Pas-de-Calais;041;Arras;02;30000;7000;23000;1200;800;21000;"
        "F;LE PEN;Marine;11550;38,50;55,00;M;MACRON;Emmanuel;9450;31,50;45,00\n"
    )
    df = parse_ministere_interieur_csv(
        csv_text.encode("cp1252"),
        election="presidential",
        year=2022,
        round_num=2,
        level="commune",
        config=cfg,
    )
    assert len(df) == 2
    assert set(df["commune_code"]) == {"75056", "62041"}
    paris = df[df["commune_code"] == "75056"].iloc[0]
    assert paris["finalist_a"] == "CEN"
    assert paris["finalist_b"] == "RN"
    assert abs(paris["share_a"] - 0.80) < 1e-4
    assert abs(paris["share_b"] - 0.20) < 1e-4

    arras = df[df["commune_code"] == "62041"].iloc[0]
    assert arras["winner_bloc"] == "RN"
    assert abs(arras["RN"] - 0.55) < 1e-4


def test_select_datagouv_resource_prefers_csv_at_requested_level():
    resources = [
        {"title": "Resultats par circonscription (xlsx)", "format": "xlsx", "url": "https://example.com/circo.xlsx"},
        {"title": "Resultats par commune", "format": "csv", "url": "https://example.com/communes.csv"},
        {"title": "Resultats par circonscription legislative", "format": "csv", "url": "https://example.com/circo.csv"},
        {"title": "Resultats par bureau de vote", "format": "csv", "url": "https://example.com/bvote.csv"},
    ]
    best_circo = select_datagouv_resource(resources, level="circonscription")
    assert best_circo is not None and best_circo["url"].endswith("circo.csv")
    best_comm = select_datagouv_resource(resources, level="commune")
    assert best_comm is not None and best_comm["url"].endswith("communes.csv")
