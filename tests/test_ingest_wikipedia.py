"""Offline tests for EN/FR Wikipedia polling scrapers and house-effect calibration."""

from __future__ import annotations

import pandas as pd

from model.config import load_config
from model.ingest.wikipedia import (
    _parse_date_cell,
    _parse_html_tables,
    compute_empirical_house_priors,
)


def test_parse_bilingual_dates_and_year_inheritance():
    assert _parse_date_cell("15–17 Nov 2026") == ("2026-11-15", "2026-11-17")
    assert _parse_date_cell("du 1er au 3 avril 2022") == ("2022-04-01", "2022-04-03")
    assert _parse_date_cell("30 novembre - 2 décembre 2026") == ("2026-11-30", "2026-12-02")
    assert _parse_date_cell("28 Dec 2025 – 2 Jan 2026") == ("2025-12-28", "2026-01-02")
    assert _parse_date_cell("12–14 Oct", default_year=2026) == ("2026-10-12", "2026-10-14")


def test_parse_wikipedia_r1_scenarios_and_r2_multi_duels():
    cfg = load_config()
    html = """
    <html><body>
      <h2>2026</h2>
      <h3>First round — Hypothèse Édouard Philippe / Marine Le Pen</h3>
      <table class="wikitable">
        <tr>
          <th>Polling firm</th><th>Fieldwork date</th><th>Sample size</th>
          <th>Arthaud</th><th>Mélenchon</th><th>Glucksmann</th><th>Philippe</th>
          <th>Attal</th><th>Retailleau</th><th>Le Pen</th><th>Bardella</th><th>Zemmour</th><th>Lassalle</th>
        </tr>
        <tr>
          <td>Ifop-Fiducial[1]</td><td>10–12 Nov 2026</td><td>1,500</td>
          <td>1.5</td><td>12.0</td><td>17.0</td><td>22.0</td>
          <td>—</td><td>9.5</td><td>32.0</td><td>—</td><td>4.0</td><td>2.0</td>
        </tr>
        <tr>
          <td>Ipsos (CATI)</td><td>15–17 Nov 2026</td><td>1,200</td>
          <td>1.0</td><td>11.0</td><td>18.0</td><td>—</td>
          <td>21.0</td><td>10.0</td><td>—</td><td>33.0</td><td>4.0</td><td>2.0</td>
        </tr>
      </table>

      <h3>Deuxième tour — Duels</h3>
      <table class="wikitable">
        <tr>
          <th rowspan="2">Institut</th><th rowspan="2">Date</th><th rowspan="2">Échantillon</th>
          <th colspan="2">Le Pen vs Philippe</th>
          <th colspan="2">Bardella vs Glucksmann</th>
        </tr>
        <tr>
          <th>Marine Le Pen</th><th>Édouard Philippe</th>
          <th>Jordan Bardella</th><th>Raphaël Glucksmann</th>
        </tr>
        <tr>
          <td>Elabe</td><td>18–20 novembre 2026</td><td>1 600</td>
          <td>47%</td><td>53%</td>
          <td>51%</td><td>49%</td>
        </tr>
      </table>
    </body></html>
    """
    df = _parse_html_tables(html, election_family="presidential", config=cfg, source_tag="wikipedia_fr", cycle=2027)
    r1 = df[df["election"] == "presidential_r1"]
    r2 = df[df["election"] == "presidential_r2"]

    assert len(r1) == 2
    assert set(r1["scenario"]) == {"philippe_lepen", "attal_bardella"}
    cati_row = r1[r1["pollster"] == "Ipsos"].iloc[0]
    assert cati_row["mode"] == "cati"
    assert abs(cati_row[list(cfg.bloc_ids)].sum() - 1.0) < 1e-4

    assert len(r2) == 2
    assert set(r2["candidate_a"]) == {"Le Pen", "Bardella"}
    assert set(r2["candidate_b"]) == {"Philippe", "Glucksmann"}
    assert set(r2["bloc_a"]) == {"RN"}
    assert set(r2["bloc_b"]) == {"CEN", "SOC_ECO"}


def test_compute_empirical_house_priors():
    cfg = load_config()
    polls = pd.DataFrame(
        [
            {
                "cycle": 2022,
                "election": "presidential_r1",
                "pollster": "Ifop",
                "fieldwork_end": "2022-04-08",
                "sample_size": 1500,
                "EXG": 0.015, "LFI": 0.175, "SOC_ECO": 0.095, "CEN": 0.260,
                "LR": 0.080, "RN": 0.240, "REC": 0.085, "DIV": 0.050,
            },
            {
                "cycle": 2022,
                "election": "presidential_r1",
                "pollster": "Cluster17",
                "fieldwork_end": "2022-04-08",
                "sample_size": 1600,
                "EXG": 0.015, "LFI": 0.210, "SOC_ECO": 0.090, "CEN": 0.250,
                "LR": 0.075, "RN": 0.220, "REC": 0.090, "DIV": 0.050,
            },
        ]
    )
    official = {
        2022: {
            "EXG": 0.0133, "LFI": 0.2195, "SOC_ECO": 0.0866, "CEN": 0.2785,
            "LR": 0.0478, "RN": 0.2315, "REC": 0.0707, "DIV": 0.0521,
        }
    }
    priors = compute_empirical_house_priors(polls, official, config=cfg)
    assert set(priors["pollsters"]) == {"Cluster17", "Ifop"}
    # Cluster17 should have positive LFI house offset relative to Ifop
    assert priors["pollsters"]["Cluster17"]["LFI"] > priors["pollsters"]["Ifop"]["LFI"]
    # Centered across pollsters -> sums to ~0
    assert abs(priors["pollsters"]["Cluster17"]["LFI"] + priors["pollsters"]["Ifop"]["LFI"]) < 1e-3
