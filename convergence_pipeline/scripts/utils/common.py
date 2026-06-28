"""Shared helpers: config loading, paths, logging, period bookkeeping, run_config.

All scripts import from here so that paths and parameters stay consistent and a
single ``outputs/run_config.json`` accumulates every resolved parameter (§11.12).
"""
from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

# convergence_pipeline/ root (parent of scripts/)
ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"


def _outputs_root() -> Path:
    override = os.environ.get("CONVERGENCE_OUTPUTS")
    if not override:
        return ROOT / "outputs"
    path = Path(override)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


OUTPUTS = _outputs_root()
DATA = ROOT / "data"

# canonical output sub-directories
DIRS = {
    "occurrences": OUTPUTS / "occurrences",
    "embeddings": OUTPUTS / "embeddings",
    "discovery": OUTPUTS / "discovery",
    "c2st": OUTPUTS / "c2st",
    "mlm": OUTPUTS / "mlm_substitution",
    "stats": OUTPUTS / "stats",
    "effects": OUTPUTS / "effects",
    "figures": OUTPUTS / "figures",
    "reports": OUTPUTS / "reports",
    "logs": OUTPUTS / "logs",
}

RUN_CONFIG_JSON = OUTPUTS / "run_config.json"


def ensure_dirs() -> None:
    for d in DIRS.values():
        d.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_run_config() -> dict:
    return load_yaml(CONFIG_DIR / "run_config.yml")


def load_categories() -> dict:
    return load_yaml(CONFIG_DIR / "categories.yml")


def role_of(category: str, categories_cfg: dict) -> str:
    return categories_cfg["categories"][category]["role"]


def get_logger(name: str) -> logging.Logger:
    ensure_dirs()
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    fh = logging.FileHandler(DIRS["logs"] / f"{name}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def update_run_config(stage: str, params: dict) -> None:
    """Merge a stage's resolved parameters into outputs/run_config.json (§11.12)."""
    ensure_dirs()
    cur = {}
    if RUN_CONFIG_JSON.exists():
        try:
            cur = json.loads(RUN_CONFIG_JSON.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cur = {}
    cur.setdefault("stages", {})
    cur["stages"][stage] = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        **params,
    }
    RUN_CONFIG_JSON.write_text(
        json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ----------------------------- periods --------------------------------------

def period_label(start: int, end: int) -> str:
    return f"{start}-{end}"


def periods_from_cfg(cfg: dict):
    """Return list of (label, start, end). Honors yearly mode if requested."""
    if cfg.get("yearly"):
        years = []
        for s, e in cfg["periods"]:
            years.extend(range(int(s), int(e) + 1))
        years = sorted(set(years))
        return [(str(y), y, y) for y in years]
    return [(period_label(s, e), int(s), int(e)) for s, e in cfg["periods"]]


def assign_period(year: int, periods) -> str | None:
    for label, s, e in periods:
        if s <= year <= e:
            return label
    return None


def resolve_path(p: str) -> Path:
    """Resolve a config path relative to the pipeline ROOT (config paths are
    written relative to convergence_pipeline/)."""
    pp = Path(p)
    if pp.is_absolute():
        return pp
    return (ROOT / pp).resolve()
