from __future__ import annotations

import copy
from pathlib import Path

import yaml


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path) -> dict:
    """Load YAML; a config may say `extends: base.yaml` (relative path) to inherit and override."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    name = cfg.pop("name", path.stem)
    parent = cfg.pop("extends", None)
    if parent:
        cfg = _merge(load_config(path.parent / parent), cfg)
    cfg["name"] = name
    return cfg
