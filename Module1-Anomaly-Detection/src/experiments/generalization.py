from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.datasets.registry import NAB_ROOT, list_nab_series
from src.loaders.nab_loader import load_series
from src.preprocessing.clean import regularize
from src.timeutil import infer_step

GEN_BASE = Path("experiments/generalization")
SEED = 42
MIN_ROWS = 2000
STEP_MINUTES = 5.0
MAX_OFFGRID = 0.05
TABLE_COLUMNS = ["key", "category", "n_windows", "rows", "step_min", "offgrid_frac", "eligible", "reason"]


def read_source_keys(path: str | Path = "experiments/selected_series.yaml") -> list[str]:
    """The NAB-10 series (dev/source). Entries may be plain keys or {key: ...}."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["series"]
    return [k if isinstance(k, str) else k["key"] for k in raw]

def assign_groups(table: pd.DataFrame, seed: int = SEED) -> tuple[list[str], list[str]]:
    """Stratified by category, deterministic. Returns (selection, holdout), both sorted.
    The extra member of an odd-sized category goes to selection for even category index,
    to holdout for odd."""
    ok = table[table["eligible"]]
    selection: list[str] = []
    holdout: list[str] = []
    for i, cat in enumerate(sorted(ok["category"].unique())):
        keys = sorted(ok.loc[ok["category"] == cat, "key"])
        digest = hashlib.sha256(f"{seed}:{cat}".encode()).hexdigest()
        rng = np.random.default_rng(int(digest[:8], 16))
        order = [str(k) for k in rng.permutation(keys)]
        n_sel = (len(order) + (1 if i % 2 == 0 else 0)) // 2
        selection += order[:n_sel]
        holdout += order[n_sel:]
    return sorted(selection), sorted(holdout)


def series_table(root: str | Path, source_keys: list[str], min_rows: int = MIN_ROWS,
                 step_minutes: float = STEP_MINUTES,
                 max_offgrid: float = MAX_OFFGRID) -> pd.DataFrame:
    """One row per labelled series (>= 1 window): rows, interval, off-grid share, eligible,
    reason if not. Series with no window at all are not listed."""
    root = Path(root)
    base = list_nab_series(root, min_windows=1)
    source = set(source_keys)
    rows = []
    for key in base["key"]:
        d = load_series(root / "data" / key)
        step = float(infer_step(d.index) / pd.Timedelta(minutes=1))
        offgrid = int(regularize(d).attrs.get("n_offgrid_dropped", 0)) / len(d)
        if key in source:
            reason = "source series (NAB-10)"
        elif step != step_minutes:
            reason = f"interval {step:g} min, not {step_minutes:g}"
        elif len(d) < min_rows:
            reason = f"{len(d)} rows < {min_rows}"
        elif offgrid > max_offgrid:
            reason = f"{offgrid:.0%} of timestamps are off the {step_minutes:g}-min grid"
        else:
            reason = ""
        rows.append({"key": key, "rows": len(d), "step_min": step,
                     "offgrid_frac": round(offgrid, 4), "eligible": reason == "",
                     "reason": reason})
    if not rows:
        return pd.DataFrame(columns=TABLE_COLUMNS)
    return base.merge(pd.DataFrame(rows), on="key")[TABLE_COLUMNS]


HASH_KEYS = ("seed", "min_rows", "step_minutes", "max_offgrid_frac", "source",
             "selection", "holdout")


def split_hash(split: dict) -> str:
    """Hash over the keys that are present (split_v1 has no max_offgrid_frac and stays valid)."""
    core = {k: split[k] for k in HASH_KEYS if k in split}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def build_split(root: str | Path = NAB_ROOT, source_keys: list[str] | None = None,
                seed: int = SEED, min_rows: int = MIN_ROWS,
                step_minutes: float = STEP_MINUTES,
                max_offgrid: float = MAX_OFFGRID) -> dict:
    """Pure function: nothing is written. Same inputs -> same split and same hash."""
    source_keys = read_source_keys() if source_keys is None else list(source_keys)
    table = series_table(root, source_keys, min_rows, step_minutes, max_offgrid)
    selection, holdout = assign_groups(table, seed)
    split = {
        "seed": seed, "min_rows": min_rows, "step_minutes": step_minutes,
        "max_offgrid_frac": max_offgrid,
        "source": sorted(source_keys), "selection": selection, "holdout": holdout,
        "excluded": {r.key: r.reason for r in table.itertuples() if not r.eligible
                     and r.reason != "source series (NAB-10)"},
    }
    split["sha256"] = split_hash(split)
    return split

def save_split(split: dict, base: str | Path = GEN_BASE, name: str = "split_v1") -> Path:
    """Write <base>/<name>/split.json. Never overwrites."""
    if split.get("sha256") != split_hash(split):
        raise ValueError("split hash does not match its content")
    d = Path(base) / name
    d.mkdir(parents=True, exist_ok=False)
    p = d / "split.json"
    p.write_text(json.dumps({**split, "created": datetime.now().isoformat()}, indent=2),
                 encoding="utf-8")
    return p


def load_split(path: str | Path) -> dict:
    """Read a saved split and verify its hash (a hand-edited list is rejected)."""
    split = json.loads(Path(path).read_text(encoding="utf-8"))
    if split.get("sha256") != split_hash(split):
        raise ValueError(f"{path}: content does not match the recorded hash")
    return split