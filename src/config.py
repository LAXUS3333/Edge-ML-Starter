"""Config loading. One dict, loaded once, passed down. No globals."""
from pathlib import Path
from types import SimpleNamespace

import yaml


def _to_ns(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_ns(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_ns(v) for v in obj]
    return obj


def load_config(path):
    with open(path) as f:
        raw = yaml.safe_load(f)
    cfg = _to_ns(raw)
    cfg.raw = raw
    cfg.run.dir = Path(raw["run"]["out_dir"]) / raw["run"]["name"]
    cfg.run.dir.mkdir(parents=True, exist_ok=True)
    return cfg


def save_config(cfg, path):
    """Write the resolved config next to the checkpoint. Future you will want it."""
    with open(path, "w") as f:
        yaml.safe_dump(cfg.raw, f, sort_keys=False)
