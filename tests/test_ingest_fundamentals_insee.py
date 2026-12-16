"""Offline tests for INSEE BDM SDMX parser, executive approval scraper, and 577-seat census aggregation."""

from __future__ import annotations

import pandas as pd
import yaml

from model.bayesian.fundamentals import compute_fundamentals_prior
from model.config import load_config
from model.ingest.datagouv import load_577_constituencies
from model.ingest.fundamentals_insee import (
    _compute_latest_metric,
    aggregate_insee_communes_to_577,
    parse_approval_html,
    parse_insee_sdmx_xml,
    update_fundamentals_yaml,
)


def test_parse_insee_sdmx_xml_and_yoy_calculation():
    xml_bytes = b"""<?xml version="1.0" encoding="UTF-8"?>
    <message:StructureSpecificData xmlns:message="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/message"
                                   xmlns:ss="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/data/structurespecific">
      <message:DataSet>
        <Series IDBANK="001769682">
          <Obs TIME_PERIOD="2025-10" OBS_VALUE="118.0"/>
          <Obs TIME_PERIOD="2025-11" OBS_VALUE="118.2"/>
          <Obs TIME_PERIOD="2025-12" OBS_VALUE="118.5"/>
          <Obs TIME_PERIOD="2026-01" OBS_VALUE="118.7"/>
          <Obs TIME_PERIOD="2026-02" OBS_VALUE="119.0"/>
          <Obs TIME_PERIOD="2026-03" OBS_VALUE="119.1"/>
          <Obs TIME_PERIOD="2026-04" OBS_VALUE="119.3"/>
          <Obs TIME_PERIOD="2026-05" OBS_VALUE="119.5"/>
          <Obs TIME_PERIOD="2026-06" OBS_VALUE="119.7"/>
          <Obs TIME_PERIOD="2026-07" OBS_VALUE="119.9"/>
          <Obs TIME_PERIOD="2026-08" OBS_VALUE="120.0"/>
          <Obs TIME_PERIOD="2026-09" OBS_VALUE="120.1"/>
          <Obs TIME_PERIOD="2026-10" OBS_VALUE="120.36"/>
        </Series>
      </message:DataSet>
    </message:StructureSpecificData>
    """
    df = parse_insee_sdmx_xml(xml_bytes)
    assert len(df) == 13
    yoy = _compute_latest_metric(df, "yoy_monthly")
    assert yoy is not None
    assert abs(yoy - 2.0) < 0.05


def test_parse_executive_approval_html():
    cfg = load_config()
    html = """
    <html><body>
      <h2>2026</h2>
      <table class="wikitable">
        <tr><th>Polling firm</th><th>Fieldwork date</th><th>Sample size</th><th>Approve</th><th>Disapprove</th></tr>
        <tr><td>Ifop-Fiducial</td><td>12–14 Nov 2026</td><td>1,005</td><td>23%</td><td>74%</td></tr>
        <tr><td>Elabe</td><td>24–25 Nov 2026</td><td>1,000</td><td>25%</td><td>71%</td></tr>
      </table>
    </body></html>
    """
    df = parse_approval_html(html, config=cfg)
    assert len(df) == 2
    assert list(df["pollster"]) == ["Ifop", "Elabe"]
    assert df.iloc[0]["approve_pct"] == 23.0
    assert df.iloc[1]["net_approval_pp"] == -46.0


def test_aggregate_insee_communes_to_577_covers_all_seats():
    ref = load_577_constituencies(fetch_online=False)
    c2c = pd.DataFrame(
        [
            {"code_departement": "01", "code_commune": "001", "code_circonscription": "0101"},
            {"code_departement": "01", "code_commune": "002", "code_circonscription": "0101"},
            {"code_departement": "75", "code_commune": "056", "code_circonscription": "7501"},
        ]
    )
    census = pd.DataFrame(
        [
            {"commune_code": "01001", "population": 10000, "urban_index": 0.2, "higher_ed": 0.30, "age_60plus": 0.30, "median_income": 22000},
            {"commune_code": "01002", "population": 30000, "urban_index": 0.6, "higher_ed": 0.40, "age_60plus": 0.22, "median_income": 26000},
            {"commune_code": "75056", "population": 120000, "urban_index": 0.98, "higher_ed": 0.68, "age_60plus": 0.19, "median_income": 38000},
        ]
    )
    out = aggregate_insee_communes_to_577(census, c2c, constituency_ref=ref)
    assert out["total_constituencies"] == 577
    assert out["mapped_from_communes"] == 2
    by_id = {c["id"]: c for c in out["constituencies"]}
    # Population weighted urban_index for 01-01: (10000*0.2 + 30000*0.6)/40000 = 0.5
    assert abs(by_id["01-01"]["urban_index"] - 0.5) < 1e-4
    assert by_id["01-01"]["source"] == "insee_communes"
    assert by_id["99-01"]["source"] == "reference_fallback"
    for c in out["constituencies"]:
        for key in ("urban_index", "higher_ed", "age_60plus", "income_norm"):
            assert 0.0 <= c[key] <= 1.0


def test_update_fundamentals_yaml_offline_preserves_bayesian_compatibility(tmp_path):
    out_yaml = tmp_path / "fundamentals_2027.yaml"
    payload = update_fundamentals_yaml(fetch_online=False, output_path=out_yaml)
    assert out_yaml.exists()
    with out_yaml.open("r", encoding="utf-8") as f:
        reloaded = yaml.safe_load(f)
    assert reloaded["macro_indicators"]["inflation_yoy_pct"] == payload["macro_indicators"]["inflation_yoy_pct"]
    prior = compute_fundamentals_prior(election="presidential_r1", fundamentals_path=out_yaml)
    assert abs(sum(prior["shares"].values()) - 1.0) < 1e-3
