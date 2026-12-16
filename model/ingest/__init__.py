"""Data ingestion modules for polling, official election results, and INSEE fundamentals."""

from model.ingest.datagouv import (
    build_577_constituency_reference,
    build_historical_election_datasets,
    fetch_election_results,
    load_577_constituencies,
    parse_ministere_interieur_csv,
)
from model.ingest.fundamentals_insee import (
    aggregate_insee_communes_to_577,
    build_insee_demographics_577,
    fetch_executive_approval,
    fetch_insee_macro_indicators,
    parse_approval_html,
    parse_insee_sdmx_xml,
    update_fundamentals_yaml,
)
from model.ingest.loader import load_all_polls, load_historical_polls, load_manual_polls
from model.ingest.schema import (
    infer_scenario_id,
    map_candidate_columns_to_blocs,
    normalize_candidate_name,
    normalize_pollster_name,
    resolve_candidate_bloc,
    validate_and_normalize_polls,
    validate_election_results_df,
)
from model.ingest.wikipedia import (
    compute_empirical_house_priors,
    fetch_historical_final_polls,
    fetch_wikipedia_polls,
    save_empirical_house_priors,
)

__all__ = [
    "aggregate_insee_communes_to_577",
    "build_577_constituency_reference",
    "build_historical_election_datasets",
    "build_insee_demographics_577",
    "compute_empirical_house_priors",
    "fetch_election_results",
    "fetch_executive_approval",
    "fetch_historical_final_polls",
    "fetch_insee_macro_indicators",
    "fetch_wikipedia_polls",
    "infer_scenario_id",
    "load_577_constituencies",
    "load_all_polls",
    "load_historical_polls",
    "load_manual_polls",
    "map_candidate_columns_to_blocs",
    "normalize_candidate_name",
    "normalize_pollster_name",
    "parse_approval_html",
    "parse_insee_sdmx_xml",
    "parse_ministere_interieur_csv",
    "resolve_candidate_bloc",
    "save_empirical_house_priors",
    "update_fundamentals_yaml",
    "validate_and_normalize_polls",
    "validate_election_results_df",
]
