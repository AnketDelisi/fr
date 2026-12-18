"""End-to-end v3 forecasting pipeline CLI for France 2027 Presidential & Legislative models.

Combines:
- FR + EN Wikipedia live polls (R1 + R2 + Legislative) & official data.gouv.fr 2022/2024 data
- Direct Candidate-Level PyMC Luce / Masked-Softmax State-Space Model (14 candidates + Other)
- Direct Hierarchical Candidate-Pair R2 Model + 35,245-commune EI transfer calibration
- Coupled 577-seat Legislative simulation with Presidential coattails & Dynamic MRP
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import numpy as np

from model.backtest import compute_2022_backtest, run_loeo_backtest
from model.bayesian.candidate_state_space import fit_candidate_luce_model
from model.bayesian.candidates import load_candidates_registry, simulate_candidates_from_luce
from model.bayesian.ei_calibration import calibrate_ei_from_communes
from model.bayesian.joint import simulate_joint_coattails
from model.bayesian.mrp import compute_dynamic_mrp_offsets
from model.bayesian.r2_model import fit_r2_pair_model
from model.bayesian.state_space import fit_state_space_model
from model.config import HISTORICAL_DIR, WEB_PUBLIC_DATA_DIR, ModelConfig, load_config
from model.ingest.datagouv import load_577_constituencies
from model.ingest.loader import load_all_polls

logger = logging.getLogger(__name__)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _update_forecast_history(
    out_dir: Path,
    snapshot: dict[str, Any],
    latest_polls: list[dict[str, Any]],
) -> dict[str, Any]:
    """Append or deduplicate today's forecast snapshot in history.json for tracking forecast movement."""
    hist_path = out_dir / "history.json"
    existing_snapshots: list[dict[str, Any]] = []
    if hist_path.exists():
        try:
            with hist_path.open("r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict) and isinstance(loaded.get("snapshots"), list):
                    existing_snapshots = loaded["snapshots"]
        except Exception:
            existing_snapshots = []

    snap_date = str(snapshot.get("date", ""))
    updated = [s for s in existing_snapshots if str(s.get("date", "")) != snap_date]
    updated.append(snapshot)
    updated.sort(key=lambda s: str(s.get("date", "")))
    updated = updated[-180:]  # keep up to 6 months of daily history

    payload = {
        "updated_at": snapshot.get("generated_at"),
        "n_snapshots": len(updated),
        "snapshots": updated,
        "latest_polls": latest_polls[:8],
    }
    _write_json(hist_path, payload)
    return payload


def _check_strict_convergence_gate(summary_payload: dict[str, Any], draws_per_model: int) -> tuple[bool, list[str]]:
    """Fail CI gate if any model has max_rhat > 1.05 or divergences > 2% of total draws."""
    failures: list[str] = []
    diags = summary_payload.get("diagnostics", {})
    max_div = max(2, int(round(draws_per_model * 0.02)))
    for name, d in diags.items():
        if not isinstance(d, dict):
            continue
        rhat = float(d.get("max_rhat", 99.0))
        divs = int(d.get("divergences", 999))
        if rhat > 1.05:
            failures.append(f"{name}: max_rhat={rhat:.4f} > 1.05")
        if divs > max_div:
            failures.append(f"{name}: divergences={divs} > {max_div} (2% of {draws_per_model} draws)")
    return len(failures) == 0, failures


def run_pipeline(
    mode: str = "fast",
    fetch_online: bool = False,
    output_dir: Path | None = None,
    config: ModelConfig | None = None,
    strict_gate: bool = False,
) -> dict[str, Any]:
    """Run full v4 ingestion -> Luce Candidate PyMC -> R2 Pair PyMC -> Coupled 577-seat."""
    cfg = config or load_config()
    out_dir = output_dir or WEB_PUBLIC_DATA_DIR

    if mode == "full":
        draws, tune, chains = 500, 500, 2
    else:
        draws, tune, chains = 250, 250, 2

    logger.info("Loading polls (fetch_online=%s)...", fetch_online)
    polls_df = load_all_polls(fetch_online=fetch_online, save_processed=True, config=cfg)
    n_blackout_filtered = int(polls_df.attrs.get("n_blackout_filtered", 0))

    pres_r1_polls = polls_df[polls_df["election"] == "presidential_r1"].copy()
    pres_r2_polls = polls_df[polls_df["election"] == "presidential_r2"].copy()
    leg_polls = polls_df[polls_df["election"] == "legislative_r1"].copy()

    # Run 35,245-commune EI calibration if historical commune tables are available
    ei_cal = calibrate_ei_from_communes(config=cfg)

    logger.info("Fitting PyMC Luce / Masked-Softmax Candidate State-Space model (%d R1 polls)...", len(pres_r1_polls))
    luce_fit = fit_candidate_luce_model(
        pres_r1_polls,
        election_date=cfg.presidential_r1_date,
        config=cfg,
        draws=draws,
        tune=tune,
        chains=chains,
        random_seed=202703,
    )

    logger.info("Fitting Hierarchical Candidate-Pair R2 model (%d R2 polls)...", len(pres_r2_polls))
    r2_fit = fit_r2_pair_model(
        pres_r2_polls,
        config=cfg,
        draws=max(300, draws),
        tune=max(300, tune),
        chains=chains,
        random_seed=202708,
    )

    logger.info("Simulating Presidential R1 & R2 from Luce utilities + R2 Pair posterior...")
    cand_sim = simulate_candidates_from_luce(
        u_elec_draws=luce_fit["u_elec_draws"],
        tracked_ids=luce_fit["tracked_ids"],
        r2_pair_summary=r2_fit["pair_summary"],
        polls_df=pres_r1_polls,
        config=cfg,
    )

    logger.info("Fitting Legislative R1 state-space model (%d polls)...", len(leg_polls))
    leg_fit = fit_state_space_model(
        leg_polls,
        election_date=cfg.legislative_r1_date,
        election_type="legislative_r1",
        r2_polls_df=None,
        config=cfg,
        draws=draws,
        tune=tune,
        chains=chains,
        random_seed=202706,
    )

    # Blend sparse Legislative R1 draws with 25% Presidential bloc momentum
    leg_ed_draws = leg_fit["election_day_draws"]
    pres_bloc_draws = cand_sim["bloc_r1_draws"]
    if len(pres_bloc_draws) != len(leg_ed_draws):
        rng_b = np.random.default_rng(202709)
        pres_bloc_draws = pres_bloc_draws[rng_b.integers(0, len(pres_bloc_draws), size=len(leg_ed_draws))]
    blended_leg_draws = np.clip(0.75 * leg_ed_draws + 0.25 * pres_bloc_draws, 1e-4, 0.85)
    blended_leg_draws /= blended_leg_draws.sum(axis=1, keepdims=True)

    logger.info("Loading 577 constituencies & Dynamic MRP adjustments...")
    const_data = load_577_constituencies(fetch_online=fetch_online)
    mrp_info = compute_dynamic_mrp_offsets(config=cfg, constituency_data=const_data)

    logger.info("Simulating Joint Presidential -> Legislative Coattails across 577 constituencies...")
    joint_res = simulate_joint_coattails(
        pres_winner_draws=cand_sim["winner_draws"],
        leg_r1_draws=blended_leg_draws,
        config=cfg,
        constituency_data=const_data,
        mrp_alr_offsets=mrp_info["alr_offsets"] if mrp_info["mrp_active"] else None,
    )

    leg_sim = dict(joint_res["coupled_legislative"])
    leg_sim.pop("seat_counts_draws", None)
    leg_sim.pop("desist_rates_draws", None)

    mrp_meta = {
        "mrp_active": mrp_info["mrp_active"],
        "blend_weight": mrp_info["blend_weight"],
        "n_crosstab_rows": mrp_info["n_crosstab_rows"],
        "subgroups_used": mrp_info.get("subgroups_used", []),
    }

    n_live_polls = int(polls_df["source"].astype(str).str.startswith("wikipedia").sum())
    n_live_en = int((polls_df["source"].astype(str) == "wikipedia_en").sum())
    n_live_fr = int((polls_df["source"].astype(str) == "wikipedia_fr").sum())
    n_seed_polls = int((polls_df["source"].astype(str) == "seed").sum())
    data_provenance = {
        "polls_source": "live_wikipedia_en_fr" if (n_live_en > 0 and n_live_fr > 0 and n_seed_polls == 0) else (
            "live_wikipedia" if n_live_polls > 0 and n_seed_polls == 0 else "seed_fallback"
        ),
        "n_live_polls": n_live_polls,
        "n_live_en": n_live_en,
        "n_live_fr": n_live_fr,
        "n_seed_polls": n_seed_polls,
        "n_blackout_filtered": n_blackout_filtered,
        "effectif_utile_weighted": True,
        "constituencies_source": const_data.get("source", "archetype_reference"),
        "incumbents_source": const_data.get("incumbents_source", "datagouv_2024_r1_approx"),
        "n_r2_incumbents": int(const_data.get("n_r2_incumbents", 0)),
        "house_priors_source": (
            "empirical_2017_2022_2024"
            if (HISTORICAL_DIR / "polls" / "empirical_house_priors.json").exists()
            else "reference_priors"
        ),
        "ei_commune_calibrated": ei_cal["calibrated_from_communes"],
        "ei_n_communes": ei_cal["n_communes"],
    }

    backtest = compute_2022_backtest(cfg)
    loeo_backtest = run_loeo_backtest(cfg)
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

    reg = load_candidates_registry()
    cand_meta = [
        {
            "id": c["id"],
            "name": c["name"],
            "party": c["party"],
            "bloc": c["bloc"],
            "color": next((b.color for b in cfg.blocs if b.id == c["bloc"]), "#64748b"),
        }
        for c in reg["candidates"]
        if c["id"] in luce_fit["tracked_ids"]
    ]

    presidential_payload = {
        "generated_at": generated_at,
        "election_r1_date": cfg.presidential_r1_date,
        "election_r2_date": cfg.presidential_r2_date,
        "n_polls": len(pres_r1_polls),
        "n_r2_polls": len(pres_r2_polls),
        "latest_latent": luce_fit["latest_latent"],
        "trajectory": luce_fit["trajectory"],
        "candidate_meta": cand_meta,
        "candidate_trajectory": luce_fit["candidate_trajectory"],
        "candidate_polls": luce_fit["candidate_polls"],
        "fundamentals": {
            "shares": luce_fit["fundamentals"]["shares"],
            "breakdown": luce_fit["fundamentals"]["breakdown"],
        },
        "r1_summary": cand_sim["r1_summary"],
        "r2_matchups": cand_sim["r2_matchups"],
        "candidates_top": cand_sim["candidates"][:10],
        "diagnostics": luce_fit["diagnostics"],
        "r2_diagnostics": r2_fit["diagnostics"],
    }

    candidates_payload = {
        "generated_at": generated_at,
        "election_r1_date": cfg.presidential_r1_date,
        "n_candidates": cand_sim["n_candidates"],
        "n_draws": cand_sim["n_draws"],
        "candidates": cand_sim["candidates"],
    }

    simulator_payload = {
        "generated_at": generated_at,
        **cand_sim["simulator"],
    }

    legislative_payload = {
        "generated_at": generated_at,
        "election_r1_date": cfg.legislative_r1_date,
        "election_r2_date": cfg.legislative_r2_date,
        "n_polls": len(leg_polls),
        "latest_latent": leg_fit["latest_latent"],
        "trajectory": leg_fit["trajectory"],
        "fundamentals": {
            "shares": leg_fit["fundamentals"]["shares"],
            "breakdown": leg_fit["fundamentals"]["breakdown"],
        },
        "cohabitation_probabilities": joint_res["cohabitation_probabilities"],
        "conditional_by_president": joint_res["conditional_by_president"],
        "mean_coattail_alr": joint_res["mean_coattail_alr"],
        "mrp_status": mrp_meta,
        "diagnostics": leg_fit["diagnostics"],
        **leg_sim,
    }

    joint_payload = {
        "generated_at": generated_at,
        "cohabitation_probabilities": joint_res["cohabitation_probabilities"],
        "conditional_by_president": joint_res["conditional_by_president"],
        "mean_coattail_alr": joint_res["mean_coattail_alr"],
        "mrp_status": mrp_meta,
    }

    house_effects_payload = {
        "generated_at": generated_at,
        "presidential": {
            "house_effects": luce_fit["house_effects"],
            "pollster_tau": luce_fit["pollster_tau"],
        },
        "legislative": {
            "house_effects": leg_fit["house_effects"],
            "pollster_tau": leg_fit["pollster_tau"],
        },
        "backtest_2022": backtest,
    }

    r2_records = [
        {
            "poll_id": row["poll_id"],
            "pollster": row["pollster"],
            "fieldwork_end": row["fieldwork_end"],
            "mid_date": row["mid_date"],
            "sample_size": int(row["sample_size"]),
            "candidate_a": str(row.get("candidate_a", "")),
            "candidate_b": str(row.get("candidate_b", "")),
            "bloc_a": row["bloc_a"],
            "bloc_b": row["bloc_b"],
            "share_a": float(row["share_a"]),
            "share_b": float(row["share_b"]),
        }
        for _, row in pres_r2_polls.iterrows()
    ]

    polls_payload = {
        "generated_at": generated_at,
        "presidential_r1": luce_fit["adjusted_polls"],
        "presidential_r2": r2_records,
        "legislative_r1": leg_fit["adjusted_polls"],
    }

    top_pres_winner = max(cand_sim["r1_summary"], key=lambda x: x["prob_win"])
    top_cand = cand_sim["candidates"][0] if cand_sim["candidates"] else None
    top_leg_bloc = max(leg_sim["seat_summary"], key=lambda x: x["median"])
    hung_coalition = next(c for c in leg_sim["coalitions"] if c["id"] == "hung_parliament")

    summary_payload = {
        "generated_at": generated_at,
        "mode": mode,
        "model_version": "v4.0-gold",
        "cycle": cfg.cycle,
        "presidential_r1_date": cfg.presidential_r1_date,
        "legislative_r1_date": cfg.legislative_r1_date,
        "blocs": blocs_meta,
        "data_provenance": data_provenance,
        "headline": {
            "presidential_favorite": {
                "bloc": top_pres_winner["bloc"],
                "name": top_pres_winner["name"],
                "color": top_pres_winner["color"],
                "prob_win": top_pres_winner["prob_win"],
                "r1_median": top_pres_winner["median"],
            },
            "top_candidate": top_cand,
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
            "cohabitation_probabilities": joint_res["cohabitation_probabilities"],
            "mrp_active": mrp_meta["mrp_active"],
            "vote_utile_mean": cand_sim.get("vote_utile_mean", 0.244),
            "total_polls_used": len(pres_r1_polls) + len(pres_r2_polls) + len(leg_polls),
        },
        "loeo_aggregate": loeo_backtest["aggregate"],
        "diagnostics": {
            "presidential": luce_fit["diagnostics"],
            "r2_pair_model": r2_fit["diagnostics"],
            "legislative": leg_fit["diagnostics"],
        },
    }

    # Build daily forecast snapshot + 8 newest polls for "What Moved the Forecast?"
    newest_polls_df = polls_df.sort_values("fieldwork_end", ascending=False).head(8)
    latest_polls_meta: list[dict[str, Any]] = []
    for _, p_row in newest_polls_df.iterrows():
        top_label = ""
        if str(p_row.get("election")) == "presidential_r2":
            top_label = f"{p_row.get('candidate_a', '')} {round(float(p_row.get('share_a', 0))*100, 1)}% vs {p_row.get('candidate_b', '')} {round(float(p_row.get('share_b', 0))*100, 1)}%"
        else:
            b_scores = {b: float(p_row.get(b, 0.0)) for b in cfg.bloc_ids}
            best_b = max(b_scores.items(), key=lambda kv: kv[1])
            top_label = f"{best_b[0]} {round(best_b[1]*100, 1)}%"
        latest_polls_meta.append(
            {
                "poll_id": str(p_row.get("poll_id", "")),
                "pollster": str(p_row.get("pollster", "")),
                "election": str(p_row.get("election", "")),
                "fieldwork_end": str(p_row.get("fieldwork_end", "")),
                "sample_size": int(p_row.get("sample_size", 0)),
                "effective_sample_size": int(p_row.get("effective_sample_size", p_row.get("sample_size", 0))),
                "summary": top_label,
                "source": str(p_row.get("source", "")),
            }
        )

    snapshot = {
        "date": generated_at[:10],
        "generated_at": generated_at,
        "model_version": "v4.0-gold",
        "n_polls_total": len(pres_r1_polls) + len(pres_r2_polls) + len(leg_polls),
        "top_candidate_id": top_cand["id"] if top_cand else "",
        "top_candidate_name": top_cand["name"] if top_cand else "",
        "top_candidate_prob_win": top_cand["prob_win"] if top_cand else 0.0,
        "bloc_win_probs": {r["bloc"]: r["prob_win"] for r in cand_sim["r1_summary"]},
        "leg_median_seats": {s["bloc"]: s["median"] for s in leg_sim["seat_summary"]},
        "cohabitation_prob": joint_res["cohabitation_probabilities"].get("cohabitation", 0.0),
    }

    _write_json(out_dir / "summary.json", summary_payload)
    _write_json(out_dir / "presidential.json", presidential_payload)
    _write_json(out_dir / "candidates.json", candidates_payload)
    _write_json(out_dir / "simulator.json", simulator_payload)
    _write_json(out_dir / "legislative.json", legislative_payload)
    _write_json(out_dir / "joint.json", joint_payload)
    _write_json(out_dir / "house_effects.json", house_effects_payload)
    _write_json(out_dir / "polls.json", polls_payload)
    _write_json(out_dir / "backtest.json", {"generated_at": generated_at, **loeo_backtest})
    _update_forecast_history(out_dir, snapshot, latest_polls_meta)

    if strict_gate:
        ok, failures = _check_strict_convergence_gate(summary_payload, draws_per_model=draws * chains)
        if not ok:
            raise RuntimeError("Strict MCMC convergence gate FAILED: " + "; ".join(failures))
        logger.info("Strict MCMC convergence gate PASSED (all max_rhat <= 1.05, divergences <= 2%%).")

    logger.info("Exported all v4 forecast JSON artifacts to %s", out_dir)
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run France 2027 Bayesian Electoral Forecasting Pipeline")
    parser.add_argument("--mode", choices=["fast", "full"], default="fast", help="Sampling mode (fast or full)")
    parser.add_argument("--fetch", action="store_true", help="Attempt live fetch from Wikipedia & data.gouv.fr")
    parser.add_argument("--strict-gate", action="store_true", help="Exit non-zero if any model fails MCMC convergence gate")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    summary = run_pipeline(mode=args.mode, fetch_online=args.fetch, strict_gate=args.strict_gate)
    print(json.dumps(summary["headline"], indent=2))


if __name__ == "__main__":
    main()
