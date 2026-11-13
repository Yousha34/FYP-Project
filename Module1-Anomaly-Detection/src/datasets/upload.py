from __future__ import annotations

import json
import re
import warnings as pywarnings
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from src.datasets.labels import resolve_labels
from src.timeutil import infer_step

UPLOAD_BASE = Path("data/uploads")
MAX_BYTES = 50 * 1024 * 1024
MIN_ROWS = 1000
NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
SERIES_FILE = "series.csv"


def validate_upload(
    series_csv: str | Path,
    windows_csv: str | Path | None = None,
    min_rows: int = MIN_ROWS,
    max_bytes: int = MAX_BYTES,
) -> dict:
    """Check an uploaded CSV (and optional windows CSV). Never raises for bad user data.

    Returns {"ok": bool, "errors": [...], "warnings": [...], "info": {...}}.
    Required columns: timestamp, value. Labels (optional): 'label' column or windows CSV.
    """
    errors: list[str] = []
    warnings: list[str] = []
    info: dict = {}
    p = Path(series_csv)

    if p.stat().st_size > max_bytes:
        errors.append(f"file is larger than {max_bytes // (1024 * 1024)} MB")
        return {"ok": False, "errors": errors, "warnings": warnings, "info": info}

    try:
        df = pd.read_csv(p)
    except Exception as exc:  # noqa: BLE001 - any parse failure is a user-facing error
        errors.append(f"could not read CSV: {exc}")
        return {"ok": False, "errors": errors, "warnings": warnings, "info": info}

    missing = [c for c in ("timestamp", "value") if c not in df.columns]
    if missing:
        errors.append(f"missing required column(s): {', '.join(missing)}")
        return {"ok": False, "errors": errors, "warnings": warnings, "info": info}

    with pywarnings.catch_warnings():
        pywarnings.simplefilter("ignore", UserWarning)  # unparsable formats are reported below
        ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    if ts.isna().any():
        errors.append(f"{int(ts.isna().sum())} timestamp(s) could not be parsed")
    val = pd.to_numeric(df["value"], errors="coerce")
    n_bad = int(val.isna().sum())
    if n_bad:
        frac = n_bad / max(len(df), 1)
        (errors if frac > 0.2 else warnings).append(
            f"{n_bad} value(s) are blank or not numeric ({frac:.1%}); they stay as gaps"
        )
    if len(df) < min_rows:
        errors.append(f"only {len(df)} rows; at least {min_rows} are needed")
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings, "info": info}

    clean = pd.DataFrame({"timestamp": ts, "value": val}).sort_values("timestamp", kind="stable")
    dup = clean["timestamp"].duplicated(keep="first")
    if dup.any():
        warnings.append(f"{int(dup.sum())} duplicate timestamp(s); first row kept")
    clean = clean[~dup]
    try:
        step = infer_step(pd.DatetimeIndex(clean["timestamp"]))
    except ValueError as exc:
        errors.append(str(exc))
        return {"ok": False, "errors": errors, "warnings": warnings, "info": info}

    try:
        windows, source = resolve_labels(p, windows_csv)
    except (ValueError, OSError, KeyError) as exc:
        errors.append(f"labels problem: {exc}")
        return {"ok": False, "errors": errors, "warnings": warnings, "info": info}

    start, end = clean["timestamp"].iloc[0], clean["timestamp"].iloc[-1]
    outside = [w for w in windows if w[1] < start or w[0] > end]
    if outside:
        warnings.append(f"{len(outside)} label window(s) lie outside the data's time range")
    if source != "none" and not windows:
        warnings.append("labelled, but there are no anomaly windows (F1 will be undefined)")

    info = {
        "rows": len(clean),
        "start": str(start),
        "end": str(end),
        "step_seconds": step.total_seconds(),
        "n_duplicates_dropped": int(dup.sum()),
        "labels_source": source,
        "n_windows": len(windows),
    }
    return {"ok": True, "errors": errors, "warnings": warnings, "info": info, "_clean": clean,
            "_windows": windows}


def save_upload(
    name: str,
    series_csv: str | Path,
    windows_csv: str | Path | None = None,
    base: str | Path = UPLOAD_BASE,
    overwrite: bool = False,
) -> Path:
    """Validate and store an upload in the same layout as NAB. Returns the dataset root.

    <base>/<name>/data/<name>/series.csv        (timestamp,value; UTC; sorted; no duplicates)
    <base>/<name>/labels/combined_windows.json  (series key present only when labelled)
    <base>/<name>/meta.json
    """
    if not NAME_RE.match(name):
        raise ValueError("name must be 1-40 characters: letters, digits, _ or -")
    rep = validate_upload(series_csv, windows_csv)
    if not rep["ok"]:
        raise ValueError("; ".join(rep["errors"]))

    root = Path(base) / name
    if root.exists() and not overwrite:
        raise FileExistsError(f"dataset '{name}' already exists")
    (root / "data" / name).mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)

    rep["_clean"].to_csv(root / "data" / name / SERIES_FILE, index=False)

    fmt = "%Y-%m-%d %H:%M:%S.%f"
    labels: dict[str, list[list[str]]] = {}
    if rep["info"]["labels_source"] != "none":
        labels[f"{name}/{SERIES_FILE}"] = [
            [s.strftime(fmt), e.strftime(fmt)] for s, e in rep["_windows"]
        ]
    (root / "labels" / "combined_windows.json").write_text(
        json.dumps(labels, indent=2), encoding="utf-8")

    meta = {"name": name, "key": f"{name}/{SERIES_FILE}",
            "created": datetime.now(UTC).isoformat(), **rep["info"]}
    (root / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return root