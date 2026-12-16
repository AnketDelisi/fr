"""Tests for poll schema validation, alias normalization, and manual CSV loading."""

import pandas as pd
from model.config import load_config
from model.ingest.loader import load_all_polls
from model.ingest.schema import normalize_pollster_name, validate_and_normalize_polls


def test_pollster_alias_normalization():
    cfg = load_config()
    assert normalize_pollster_name("Ifop-Fiducial", cfg) == "Ifop"
    assert normalize_pollster_name("Toluna Harris Interactive", cfg) == "Harris Interactive"
    assert normalize_pollster_name("Cluster 17", cfg) == "Cluster17"


def test_validate_and_normalize_polls_sums_to_one_and_dedups():
    cfg = load_config()
    raw = pd.DataFrame(
        [
            {
                "election": "presidential_r1",
                "pollster": "Ifop-Fiducial",
                "fieldwork_start": "2026-10-01",
                "fieldwork_end": "2026-10-03",
                "sample_size": 1500,
                "source": "manual",
                "EXG": 1.5,
                "LFI": 13.0,
                "SOC_ECO": 17.0,
                "CEN": 21.0,
                "LR": 9.5,
                "RN": 32.0,
                "REC": 3.5,
                "DIV": 2.5,
            },
            {
                "election": "presidential_r1",
                "pollster": "Ifop",
                "fieldwork_start": "2026-10-01",
                "fieldwork_end": "2026-10-03",
                "sample_size": 1500,
                "source": "wikipedia",
                "EXG": 1.5,
                "LFI": 13.0,
                "SOC_ECO": 17.0,
                "CEN": 21.0,
                "LR": 9.5,
                "RN": 32.0,
                "REC": 3.5,
                "DIV": 2.5,
            },
        ]
    )
    out = validate_and_normalize_polls(raw, cfg)
    assert len(out) == 1
    assert out.iloc[0]["pollster"] == "Ifop"
    assert out.iloc[0]["source"] == "manual"
    row_sum = out[list(cfg.bloc_ids)].sum(axis=1).iloc[0]
    assert abs(row_sum - 1.0) < 1e-4


def test_load_all_polls_includes_seed_and_manual():
    df = load_all_polls(fetch_online=False, save_processed=False)
    assert not df.empty
    assert set(df["election"]).issuperset({"presidential_r1", "legislative_r1"})


def test_r2_candidate_matchups_auto_resolve_and_preserve_distinct_duels():
    from model.ingest.schema import infer_scenario_id, resolve_candidate_bloc

    cfg = load_config()
    assert resolve_candidate_bloc("Marine Le Pen", cfg) == "RN"
    assert resolve_candidate_bloc("Édouard Philippe", cfg) == "CEN"
    assert resolve_candidate_bloc("UXD", cfg) == "RN"
    assert resolve_candidate_bloc("NFP", cfg) == "SOC_ECO"

    assert infer_scenario_id(["Marine Le Pen", "Édouard Philippe", "Jean-Luc Mélenchon"]) == "philippe_lepen"
    assert infer_scenario_id(["Jordan Bardella", "Gabriel Attal", "Raphaël Glucksmann"]) == "united_left_bardella"

    raw = pd.DataFrame(
        [
            {
                "election": "presidential_r2",
                "pollster": "Ifop",
                "fieldwork_end": "2026-11-10",
                "sample_size": 1500,
                "candidate_a": "Marine Le Pen",
                "candidate_b": "Édouard Philippe",
                "share_a": 47.0,
                "share_b": 53.0,
                "source": "wikipedia_fr",
            },
            {
                "election": "presidential_r2",
                "pollster": "Ifop",
                "fieldwork_end": "2026-11-10",
                "sample_size": 1500,
                "candidate_a": "Jordan Bardella",
                "candidate_b": "Édouard Philippe",
                "share_a": 49.0,
                "share_b": 51.0,
                "source": "wikipedia_fr",
            },
        ]
    )
    out = validate_and_normalize_polls(raw, cfg)
    assert len(out) == 2
    assert set(out["bloc_a"]) == {"RN"}
    assert set(out["bloc_b"]) == {"CEN"}
    assert set(out["candidate_a"]) == {"Le Pen", "Bardella"}
    assert abs(out["share_a"].iloc[0] + out["share_b"].iloc[0] - 1.0) < 1e-6

