from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
from joblib import Parallel, delayed

from src.evaluation.events import pool_events
from src.pipeline import run_one

logging.getLogger("src").setLevel(logging.ERROR)

CHOSEN = Path("experiments/chosen_config.yaml")
SELECTED = Path("experiments/selected_series.yaml")
MODELS = ("zscore", "iforest", "lof", "ocsvm")


def _flat(m: dict) -> dict:
    return {k: v for k, v in m.items() if isinstance(v, (int, float))}


def _job(model, key, cfg, eval_on, final):
    a = cfg["alerts"]
    r = run_one(key, model, params=cfg[model]["params"], eval_on=eval_on, final=final,
                pct=cfg[model]["pct"], k=a["k"], n=a["n"],
                cool=pd.Timedelta(minutes=a["cooldown_minutes"]))
    return model, key, r["metrics"]


def run_grid(eval_on: str, final: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """4 models x selected series with the frozen chosen_config. Returns (per_series, pooled)."""
    cfg = yaml.safe_load(CHOSEN.read_text(encoding="utf-8"))
    series = yaml.safe_load(SELECTED.read_text(encoding="utf-8"))["series"]
    tasks = [(m, k) for m in MODELS for k in series]
    out = Parallel(n_jobs=4)(delayed(_job)(m, k, cfg, eval_on, final) for m, k in tasks)

    per = pd.DataFrame([{"model": m, "series": k, **_flat(x)} for m, k, x in out])
    pooled_rows = []
    for m in MODELS:
        ms = [x for mm, _, x in out if mm == m]
        pooled_rows.append({"model": m, **_flat(pool_events(ms))})
    return per, pd.DataFrame(pooled_rows)


def save_results(per: pd.DataFrame, pooled: pd.DataFrame, tag: str) -> Path:
    d = Path("experiments/results") / f"{tag}_{datetime.now():%Y%m%d_%H%M%S}"
    d.mkdir(parents=True, exist_ok=True)
    per.to_csv(d / "per_series.csv", index=False)
    pooled.to_csv(d / "table_a_pooled.csv", index=False)
    for f in (CHOSEN, SELECTED, Path("requirements.lock.txt")):
        if f.exists():
            shutil.copy(f, d / f.name)

    try:
        git = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        git = "no-git-commit-yet"

    meta = {"git": git, "chosen_config_sha256": hashlib.sha256(CHOSEN.read_bytes()).hexdigest()}
    (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return d


def main() -> None:
    per, pooled = run_grid("val")
    d = save_results(per, pooled, "val")
    cols = ["model", "n_windows", "n_detected", "n_alerts", "precision", "recall", "f1",
            "false_alarms_per_day", "delay_minutes"]
    print(pooled[cols].to_string(index=False))
    print(f"\nSaved to {d}")


if __name__ == "__main__":
    main()