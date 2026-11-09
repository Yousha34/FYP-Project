from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.datasets.upload import UPLOAD_BASE

NAB_ROOT = Path("data/raw/NAB")


def list_nab_series(root: str | Path = NAB_ROOT, min_windows: int = 0) -> pd.DataFrame:
    """All NAB series: key ('category/file.csv'), category, file, n_windows (from labels json)."""
    root = Path(root)
    labels_path = root / "labels" / "combined_windows.json"
    if not (root / "data").exists() or not labels_path.exists():
        return pd.DataFrame(columns=["key", "category", "file", "n_windows"])
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    rows = []
    for csv in sorted((root / "data").glob("*/*.csv")):
        key = f"{csv.parent.name}/{csv.name}"
        rows.append({"key": key, "category": csv.parent.name, "file": csv.name,
                     "n_windows": len(labels.get(key, []))})
    df = pd.DataFrame(rows, columns=["key", "category", "file", "n_windows"])
    return df[df["n_windows"] >= min_windows].reset_index(drop=True)


def list_uploads(base: str | Path = UPLOAD_BASE) -> list[dict]:
    """Stored uploads (each has meta.json). 'root' is what run_one(root=...) expects."""
    base = Path(base)
    out = []
    if base.exists():
        for meta in sorted(base.glob("*/meta.json")):
            m = json.loads(meta.read_text(encoding="utf-8"))
            m["root"] = str(meta.parent)
            out.append(m)
    return out


def list_datasets(
    nab_root: str | Path = NAB_ROOT, upload_base: str | Path = UPLOAD_BASE
) -> list[dict]:
    """[{dataset_id, kind, root}] : 'nab' (if cloned) plus one entry per upload."""
    out = []
    if (Path(nab_root) / "data").exists():
        out.append({"dataset_id": "nab", "kind": "nab", "root": str(nab_root)})
    for m in list_uploads(upload_base):
        out.append({"dataset_id": m["name"], "kind": "upload", "root": m["root"]})
    return out