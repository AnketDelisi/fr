"""Historical backtest & empirical calibration against 2022 Presidential results."""

from __future__ import annotations

import json
from typing import Any
import numpy as np

from model.config import REFERENCE_DIR, ModelConfig, load_config


def compute_2022_backtest(config: ModelConfig | None = None) -> dict[str, Any]:
    """Evaluate 2022 final polls against official Ministère de l'Intérieur R1 results."""
    cfg = config or load_config()
    path = REFERENCE_DIR / "historical_2022_pres.json"
    with path.open("r", encoding="utf-8") as f:
        hist = json.load(f)

    actual = hist["r1_results"]
    blocs = list(cfg.bloc_ids)
    polls = hist["final_polls_r1"]

    pollster_errors: list[dict[str, Any]] = []
    sq_errors = []
    abs_errors = []

    for p in polls:
        diffs = {}
        for b in blocs:
            err = float(p["shares"][b]) - float(actual[b])
            diffs[b] = round(err, 4)
            sq_errors.append(err ** 2)
            abs_errors.append(abs(err))
        pollster_errors.append(
            {
                "pollster": p["pollster"],
                "sample_size": p["sample_size"],
                "errors_by_bloc": diffs,
            }
        )

    mean_bias_by_bloc = {
        b: round(float(np.mean([pe["errors_by_bloc"][b] for pe in pollster_errors])), 4)
        for b in blocs
    }

    return {
        "election": hist["election"],
        "r1_date": hist["r1_date"],
        "rmse_pp": round(float(np.sqrt(np.mean(sq_errors)) * 100.0), 2),
        "mae_pp": round(float(np.mean(abs_errors) * 100.0), 2),
        "mean_industry_bias_2022": mean_bias_by_bloc,
        "pollster_errors": pollster_errors,
    }
