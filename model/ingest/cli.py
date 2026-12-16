"""CLI entry point for building historical election datasets, scraping polls, and updating INSEE fundamentals."""

from __future__ import annotations

import argparse
import logging

from model.config import HISTORICAL_DIR, REFERENCE_DIR, load_config
from model.ingest.datagouv import build_historical_election_datasets, fetch_election_results
from model.ingest.fundamentals_insee import (
    build_insee_demographics_577,
    update_fundamentals_yaml,
)
from model.ingest.loader import load_all_polls, load_historical_polls
from model.ingest.wikipedia import compute_empirical_house_priors, save_empirical_house_priors

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ADFR Production Data Scrapers & Historical Dataset Builders"
    )
    parser.add_argument("--elections", action="store_true", help="Build 2017/2022 Pres & 2022/2024 Leg datasets")
    parser.add_argument("--polls", action="store_true", help="Fetch and merge live 2027 Wikipedia polls")
    parser.add_argument("--historical-polls", action="store_true", help="Fetch 2017/2022/2024 final polls & house priors")
    parser.add_argument("--fundamentals", action="store_true", help="Fetch INSEE BDM macro + approval & update YAML")
    parser.add_argument("--demographics", action="store_true", help="Build 577-circonscription INSEE demographics")
    parser.add_argument("--all", action="store_true", help="Run all ingestion & historical builders")
    parser.add_argument("--offline", action="store_true", help="Skip network requests and use local/cached data")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    fetch_online = not args.offline
    cfg = load_config()

    run_all = args.all or not any(
        (args.elections, args.polls, args.historical_polls, args.fundamentals, args.demographics)
    )

    if run_all or args.elections:
        written = build_historical_election_datasets(fetch_online=fetch_online, config=cfg)
        logger.info("Built %d historical election dataset files", len(written))

    if run_all or args.polls:
        df_polls = load_all_polls(fetch_online=fetch_online, save_processed=True, config=cfg)
        logger.info("Loaded %d total 2027-cycle polls", len(df_polls))

    if run_all or args.historical_polls:
        hist_polls = load_historical_polls(fetch_online=fetch_online, save_historical=True, config=cfg)
        logger.info("Loaded %d historical final polls", len(hist_polls))
        if not hist_polls.empty:
            official_by_cycle: dict[int, dict[str, float]] = {}
            for cyc, elec in ((2017, "presidential"), (2022, "presidential"), (2024, "legislative")):
                res_df = fetch_election_results(
                    election=elec,
                    year=cyc,
                    round_num=1,
                    level="circonscription",
                    fetch_online=False,
                    config=cfg,
                )
                if not res_df.empty:
                    tot = {b: float(res_df[f"votes_{b}"].sum()) for b in cfg.bloc_ids}
                    s = sum(tot.values())
                    if s > 0:
                        official_by_cycle[cyc] = {b: v / s for b, v in tot.items()}
            if official_by_cycle:
                priors = compute_empirical_house_priors(hist_polls, official_by_cycle, config=cfg)
                out_p = save_empirical_house_priors(
                    priors,
                    output_path=HISTORICAL_DIR / "polls" / "empirical_house_priors.json",
                )
                logger.info("Saved empirical house priors to %s", out_p)

    if run_all or args.fundamentals:
        payload = update_fundamentals_yaml(
            fetch_online=fetch_online,
            output_path=REFERENCE_DIR / "fundamentals_2027.yaml",
            config=cfg,
        )
        logger.info("Updated fundamentals_2027.yaml macro_indicators: %s", payload.get("macro_indicators"))

    if run_all or args.demographics:
        demog = build_insee_demographics_577(
            fetch_online=fetch_online,
            output_path=REFERENCE_DIR / "insee_demographics_577.json",
        )
        logger.info("Built INSEE 577 demographics (%d constituencies)", demog.get("total_constituencies", 0))


if __name__ == "__main__":
    main()
