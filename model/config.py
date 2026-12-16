"""Configuration loader for the France 2027 Electoral Forecasting Model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
HISTORICAL_DIR = DATA_DIR / "historical"
REFERENCE_DIR = DATA_DIR / "reference"
MANUAL_DIR = DATA_DIR / "manual"
PROCESSED_DIR = DATA_DIR / "processed"
WEB_PUBLIC_DATA_DIR = ROOT_DIR / "web" / "public" / "data"


@dataclass(frozen=True)
class BlocInfo:
    id: str
    name: str
    short_name: str
    description: str
    color: str
    coalition: str
    prior_2027_pres: float
    prior_2027_leg: float
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class ModelConfig:
    cycle: int
    presidential_r1_date: str
    presidential_r2_date: str
    legislative_r1_date: str
    legislative_r2_date: str
    blocs: tuple[BlocInfo, ...]
    bloc_ids: tuple[str, ...]
    reference_bloc: str
    pollsters: dict[str, dict[str, Any]]
    ideological_positions: dict[str, float]
    turnout_retention_matrix: dict[str, float]


def load_config(config_path: Path | None = None) -> ModelConfig:
    """Load canonical bloc and election configuration from blocs.yaml."""
    path = config_path or (REFERENCE_DIR / "blocs.yaml")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    blocs = tuple(
        BlocInfo(
            id=b["id"],
            name=b["name"],
            short_name=b["short_name"],
            description=b["description"],
            color=b["color"],
            coalition=b["coalition"],
            prior_2027_pres=float(b["prior_2027_pres"]),
            prior_2027_leg=float(b["prior_2027_leg"]),
            aliases=tuple(b.get("aliases", [])),
        )
        for b in raw["blocs"]
    )
    return ModelConfig(
        cycle=int(raw["cycle"]),
        presidential_r1_date=str(raw["presidential_r1_date"]),
        presidential_r2_date=str(raw["presidential_r2_date"]),
        legislative_r1_date=str(raw["legislative_r1_date"]),
        legislative_r2_date=str(raw["legislative_r2_date"]),
        blocs=blocs,
        bloc_ids=tuple(b.id for b in blocs),
        reference_bloc=str(raw["reference_bloc"]),
        pollsters=dict(raw["pollsters"]),
        ideological_positions={k: float(v) for k, v in raw["ideological_positions"].items()},
        turnout_retention_matrix={k: float(v) for k, v in raw["turnout_retention_matrix"].items()},
    )
