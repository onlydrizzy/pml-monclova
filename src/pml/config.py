from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    with open(Path(path) if path else ROOT / "configs" / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = str(ROOT)
    return cfg


def rpath(cfg: dict, p: str) -> Path:
    """Resuelve una ruta relativa a la raíz del repositorio."""
    p = Path(p)
    return p if p.is_absolute() else Path(cfg["_root"]) / p
