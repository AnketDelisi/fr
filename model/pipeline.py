"""End-to-end forecasting pipeline CLI for France 2027 Presidential & Legislative models."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from model.backtest import compute_2022_backtest
from model.bayesian.legislative import simulate_legislative_577
from model.bayesian.presidential import simulate_presidential
from model.bayesian.state_space import fit_state_space_model
from model.config import WEB_PUBLIC_DATA_DIR, ModelConfig, load_config
from model.ingest.datagouv import load_577_constituencies
from model.ingest.loader import load_all_polls

logger = logging.getLogger(__name__)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def run_pipeline(
    mode: str = "fast",
    fetch_online: bool = False,
    output_dir: Path | None = None,
    config: ModelConfig | None = None,
) -> dict[str, Any]:
    """Run full ingestion -> PyMC state-space -> R1/R2 Presidential -> 577-seat Legislative."""
    cfg = config or load_config()
    out_dir = output_dir or WEB_PUBLIC_DATA_DIR

    if mode == "full":
        draws, tune, chains = 600, 600, 2
    else:
        draws, tune, chains = 250, 250, 2

    logger.info("Loading polls (fetch_online=%s)...", fetch_online)
    polls_df = load_all_polls(fetch_online=fetch_online, save_processed=True, config=cfg)

    pres_polls = polls_df[polls_df["election"] == "presidential_r1"].copy()
    leg_polls = polls_df[polls_df["election"] == "legislative_r1"].copy()

    logger.info("Fitting PyMC Bayesian state-space model for Presidential R1 (%d polls)...", len(pres_polls))
    pres_fit = fit_state_space_model(
        pres_polls,
        election_date=cfg.presidential_r1_date,
        prior_shares={b.id: b.prior_2027_pres for b in cfg.blocs},
        config=cfg,
        draws=draws,
        tune=tune,
        chains=chains,
        random_seed=202704,
    )

    logger.info("Fitting PyMC Bayesian state-space model for Legislative R1 (%d polls)...", len(leg_polls))
    leg_fit = fit_state_space_model(
        leg_polls,
        election_date=cfg.legislative_r1_date,
        prior_shares={b.id: b.prior_2027_leg for b in cfg.blocs},
        config=cfg,
        draws=draws,
        tune=tune,
        chains=chains,
        random_seed=202706,
    )

    logger.info("Simulating Presidential R1 & R2 matchups...")
    pres_sim = simulate_presidential(pres_fit["election_day_draws"], config=cfg)

    logger.info("Simulating 577 Legislative constituencies...")
    const_data = load_577_constituencies(fetch_online=fetch_online)
    leg_sim = simulate_legislative_577(
        leg_fit["election_day_draws"],
        config=cfg,
        constituency_data=const_data,
    )

    backtest = compute_2022_backtest(cfg)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    blocs_meta = [
        {
            "id": b.id,
            "name": b.name,
            "short_name": b.short_name,
            "description": b.description,
            "color": b.color,
            "coalition": b.coalition,
        }
        for b in cfg.blocs
    ]

    presidential_payload = {
        "generated_at": generated_at,
        "election_r1_date": cfg.presidential_r1_date,
        "election_r2_date": cfg.presidential_r2_date,
        "n_polls": len(pres_polls),
        "latest_latent": pres_fit["latest_latent"],
        "trajectory": pres_fit["trajectory"],
        "r1_summary": pres_sim["r1_summary"],
        "r2_matchups": pres_sim["r2_matchups"],
        "diagnostics": pres_fit["diagnostics"],
    }

    legislative_payload = {
        "generated_at": generated_at,
        "election_r1_date": cfg.legislative_r1_date,
        "election_r2_date": cfg.legislative_r2_date,
        "n_polls": len(leg_polls),
        "latest_latent": leg_fit["latest_latent"],
        "trajectory": leg_fit["trajectory"],
        "diagnostics": leg_fit["diagnostics"],
        **leg_sim,
    }

    house_effects_payload = {
        "generated_at": generated_at,
        "presidential": {
            "house_effects": pres_fit["house_effects"],
            "pollster_tau": pres_fit["pollster_tau"],
        },
        "legislative": {
            "house_effects": leg_fit["house_effects"],
            "pollster_tau": leg_fit["pollster_tau"],
        },
        "backtest_2022": backtest,
    }

    polls_payload = {
        "generated_at": generated_at,
        "presidential_r1": pres_fit["adjusted_polls"],
        "legislative_r1": leg_fit["adjusted_polls"],
    }

    top_pres_winner = max(pres_sim["r1_summary"], key=lambda x: x["prob_win"])
    top_leg_bloc = max(leg_sim["seat_summary"], key=lambda x: x["median"])
    hung_coalition = next(c for c in leg_sim["coalitions"] if c["id"] == "hung_parliament")

    summary_payload = {
        "generated_at": generated_at,
        "mode": mode,
        "cycle": cfg.cycle,
        "presidential_r1_date": cfg.presidential_r1_date,
        "legislative_r1_date": cfg.legislative_r1_date,
        "blocs": blocs_meta,
        "headline": {
            "presidential_favorite": {
                "bloc": top_pres_winner["bloc"],
                "name": top_pres_winner["name"],
                "color": top_pres_winner["color"],
                "prob_win": top_pres_winner["prob_win"],
                "r1_median": top_pres_winner["median"],
            },
            "legislative_largest_bloc": {
                "bloc": top_leg_bloc["bloc"],
                "name": top_leg_bloc["name"],
                "color": top_leg_bloc["color"],
                "median_seats": top_leg_bloc["median"],
                "q05": top_leg_bloc["q05"],
                "q95": top_leg_bloc["q95"],
                "prob_289": top_leg_bloc["prob_abs_majority"],
            },
            "prob_hung_parliament": hung_coalition["prob_289"],
            "total_polls_used": len(pres_polls) + len(leg_polls),
        },
        "diagnostics": {
            "presidential": pres_fit["diagnostics"],
            "legislative": leg_fit["diagnostics"],
        },
    }

    _write_json(out_dir / "summary.json", summary_payload)
    _write_json(out_dir / "presidential.json", presidential_payload)
    _write_json(out_dir / "legislative.json", legislative_payload)
    _write_json(out_dir / "house_effects.json", house_effects_payload)
    _write_json(out_dir / "polls.json", polls_payload)

    logger.info("Exported all forecast JSON artifacts to %s", out_dir)
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run France 2027 Bayesian Electoral Forecasting Pipeline")
    parser.add_argument("--mode", choices=["fast", "full"], default="fast", help="Sampling mode (fast or full)")
    parser.add_argument("--fetch", action="store_true", help="Attempt live fetch from Wikipedia & data.gouv.fr")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    summary = run_pipeline(mode=args.mode, fetch_online=args.fetch)
    print(json.dumps(summary["headline"], indent=2))


if __name__ == "__main__":
    main()
