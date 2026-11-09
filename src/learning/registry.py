from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def jsonable(o):
    """Plain-JSON copy: NaN -> null, numpy/pandas scalars -> python values."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (pd.Timestamp, pd.Timedelta)):
        return str(o)
    return o


def slug(key: str) -> str:
    return key.replace("/", "__")


def version_dir(run_dir: str | Path, version: int) -> Path:
    return Path(run_dir) / "registry" / f"v{version}"


def save_version(run_dir: str | Path, version: int, models: dict, meta: dict) -> Path:
    """One folder per version: one <series>.joblib per series + meta.json."""
    d = version_dir(run_dir, version)
    d.mkdir(parents=True, exist_ok=False)
    for key, det in models.items():
        joblib.dump(det, d / f"{slug(key)}.joblib")
    (d / "meta.json").write_text(json.dumps(jsonable(meta), indent=2), encoding="utf-8")
    return d


def list_versions(run_dir: str | Path) -> list[int]:
    base = Path(run_dir) / "registry"
    if not base.exists():
        return []
    return sorted(int(p.name[1:]) for p in base.glob("v*") if p.name[1:].isdigit())


def read_meta(run_dir: str | Path, version: int) -> dict:
    return json.loads((version_dir(run_dir, version) / "meta.json").read_text(encoding="utf-8"))


def write_active(run_dir: str | Path, version: int) -> None:
    (Path(run_dir) / "active.txt").write_text(f"v{version}\n", encoding="utf-8")


def read_active(run_dir: str | Path) -> int | None:
    p = Path(run_dir) / "active.txt"
    return int(p.read_text(encoding="utf-8").strip().lstrip("v")) if p.exists() else None


def load_model(run_dir: str | Path, version: int, key: str):
    return joblib.load(version_dir(run_dir, version) / f"{slug(key)}.joblib")


def load_champion(run_dir: str | Path, key: str):
    v = read_active(run_dir)
    if v is None:
        raise FileNotFoundError("no champion recorded for this run")
    return load_model(run_dir, v, key)