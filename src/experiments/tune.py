from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
from joblib import Parallel, delayed

from src.evaluation.events import pool_events
from src.pipeline import run_one

logging.getLogger("src").setLevel(logging.ERROR)

GRID = {
    "zscore": [{}],
    "iforest": [{"n_estimators": v} for v in (100, 200, 400)],
    "lof": [{"n_neighbors": v} for v in (10, 20, 40)],
    "ocsvm": [{"nu": v} for v in (0.01, 0.02, 0.05)],
}
DEFAULTS = {
    "zscore": {},
    "iforest": {"n_estimators": 200},
    "lof": {"n_neighbors": 20},
    "ocsvm": {"nu": 0.02},
}
PCTS = (97.0, 99.0, 99.5, 99.9)
DEFAULT_PCT = 99.0


def _job(model: str, params: dict, pct: float, key: str) -> dict:
    r = run_one(key, model, params=params, eval_on="val", pct=pct)  # validation only
    return {"model": model, "params": json.dumps(params, sort_keys=True), "pct": pct,
            "series": key, "metrics": r["metrics"]}


def main() -> None:
    with open("experiments/selected_series.yaml", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    series = cfg["series"]
    tasks = [(m, p, pct, k) for m, plist in GRID.items() for p in plist
             for pct in PCTS for k in series]
    print(f"{len(tasks)} runs on validation (test is not touched)")

    out = Parallel(n_jobs=4, verbose=5)(delayed(_job)(*t) for t in tasks)

    rows = []
    groups: dict[tuple, list[dict]] = {}
    for o in out:
        groups.setdefault((o["model"], o["params"], o["pct"]), []).append(o["metrics"])
    for (model, params, pct), ms in groups.items():
        pooled = pool_events(ms)
        if "f1" not in pooled:
            raise KeyError(f"'f1' not in pooled metrics, keys: {list(pooled)}")
        rows.append({"model": model, "params": params, "pct": pct,
                     **{k: v for k, v in pooled.items() if isinstance(v, (int, float))}})
    df = pd.DataFrame(rows)

    # Selection: highest pooled val F1 (NaN = no detection -> 0, rounded to 2 decimals).
    # Ties go to the config closest to defaults (less overfitting on only 6 val windows).
    df["f1_rank"] = df["f1"].fillna(0).round(2)
    df["dist_default"] = [
        int(json.loads(p) != DEFAULTS[m]) + int(pct != DEFAULT_PCT)
        for m, p, pct in zip(df["model"], df["params"], df["pct"])
    ]
    df = df.sort_values(["model", "f1_rank", "dist_default"], ascending=[True, False, True])

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    res_dir = Path("experiments/results")
    res_dir.mkdir(parents=True, exist_ok=True)
    csv_path = res_dir / f"tuning_{ts}.csv"
    df.to_csv(csv_path, index=False)

    chosen = {}
    for model, g in df.groupby("model"):
        best = g.iloc[0]  # already sorted
        chosen[model] = {"params": json.loads(best["params"]), "pct": float(best["pct"])}
    chosen["alerts"] = {"k": 3, "n": 5, "cooldown_minutes": 15}
    chosen["tuned_on"] = "validation only, pooled over selected_series.yaml"
    with open("experiments/chosen_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(chosen, f, sort_keys=True)

    print(df.groupby("model").head(3).to_string(index=False))
    print(f"\nSaved: {csv_path}\nSaved: experiments/chosen_config.yaml")


if __name__ == "__main__":
    main()