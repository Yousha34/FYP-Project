from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from src.config import FEATURE_CFG, feature_columns
from src.loaders.nab_loader import load_series
from src.preprocessing.clean import regularize
from src.timeutil import infer_step

STRATEGY_BASE = Path("experiments/strategies")
SCHEMA_VERSION = 1
MODELS = ("zscore", "iforest", "lof", "ocsvm")
STATUSES = ("supported", "baseline", "experimental", "not_supported")
# Values below are the ones evaluated in experiments/generalization (policy A, split_v2).
ALERT_POLICY = {"k": 3, "n": 5, "cooldown_minutes": 15}
LAYOUT = {"fit": 0.30, "cal": 0.15, "eval_from": 0.45}
RECIPE_KEYS = ("strategy_id", "version", "detector", "percentile", "alert_policy", "layout",
               "feature_cfg", "interval_minutes", "min_rows", "max_offgrid_frac",
               "execution_policy", "schema_version")


@dataclass(frozen=True)
class Strategy:
    strategy_id: str
    version: int
    detector: dict  # {"model": str, "params": dict}
    percentile: float
    alert_policy: dict  # {"k", "n", "cooldown_minutes"}
    layout: dict  # fractions of the series: {"fit", "cal", "eval_from"}
    feature_cfg: dict
    interval_minutes: float = 5.0
    min_rows: int = 2000
    max_offgrid_frac: float = 0.05
    execution_policy: str = "adapt"
    status: str = "experimental"
    parent: str | None = None
    evidence: dict = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION


# ---------- identity and validation ----------

def recipe_hash(s: Strategy) -> str:
    """Hash of what decides the predictions. Evidence, status and parent are NOT part of it."""
    d = asdict(s)
    core = {k: d[k] for k in RECIPE_KEYS}
    core["feature_columns"] = feature_columns(s.feature_cfg)
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def validate_strategy(s: Strategy) -> list[str]:
    """Problems with the recipe itself (empty list = valid)."""
    p: list[str] = []
    model = s.detector.get("model") if isinstance(s.detector, dict) else None
    if model not in MODELS:
        p.append(f"unknown detector '{model}'")
    if isinstance(s.detector, dict) and not isinstance(s.detector.get("params", {}), dict):
        p.append("detector params must be a dict")
    if not 0 < s.percentile < 100:
        p.append("percentile must be between 0 and 100")
    ap = s.alert_policy
    if not isinstance(ap, dict) or not {"k", "n", "cooldown_minutes"} <= set(ap):
        p.append("alert_policy needs k, n, cooldown_minutes")
    elif not 1 <= ap["k"] <= ap["n"] or ap["cooldown_minutes"] < 0:
        p.append("alert_policy needs 1 <= k <= n and cooldown_minutes >= 0")
    lay = s.layout
    if not isinstance(lay, dict) or not {"fit", "cal", "eval_from"} <= set(lay):
        p.append("layout needs fit, cal, eval_from")
    elif not (lay["fit"] > 0 and lay["cal"] > 0 and lay["eval_from"] < 1
              and abs(lay["fit"] + lay["cal"] - lay["eval_from"]) < 1e-9):
        p.append("layout must satisfy fit > 0, cal > 0, fit + cal = eval_from < 1")
    if not isinstance(s.feature_cfg, dict) or not {"windows", "lags", "min_frac"} <= set(
            s.feature_cfg):
        p.append("feature_cfg needs windows, lags, min_frac")
    if s.execution_policy != "adapt":
        p.append("only the 'adapt' execution policy has held-out evidence")
    if s.interval_minutes <= 0 or s.min_rows < 1 or not 0 <= s.max_offgrid_frac < 1:
        p.append("need interval_minutes > 0, min_rows >= 1, 0 <= max_offgrid_frac < 1")
    if s.status not in STATUSES:
        p.append(f"status must be one of {STATUSES}")
    if s.version < 1 or not s.strategy_id:
        p.append("need a strategy_id and version >= 1")
    return p


def series_meta(csv_path: str | Path) -> dict:
    """What compatibility needs to know about a series. Reads values/timestamps only (no labels)."""
    raw = load_series(csv_path)
    step = infer_step(raw.index) / pd.Timedelta(minutes=1)
    dropped = int(regularize(raw).attrs.get("n_offgrid_dropped", 0))
    return {"rows": len(raw), "interval_minutes": float(step), "offgrid_frac": dropped / len(raw)}


def validate_strategy_for_series(s: Strategy, meta: dict) -> list[str]:
    """Why this strategy cannot run on this series (empty list = compatible)."""
    own = validate_strategy(s)
    if own:
        return [f"strategy is invalid: {x}" for x in own]
    missing = {"rows", "interval_minutes", "offgrid_frac"} - set(meta)
    if missing:
        return [f"series metadata missing: {sorted(missing)}"]
    out: list[str] = []
    if meta["interval_minutes"] != s.interval_minutes:
        out.append(f"interval {meta['interval_minutes']:g} min, strategy needs "
                   f"{s.interval_minutes:g} min")
    if meta["rows"] < s.min_rows:
        out.append(f"{meta['rows']} rows, strategy needs at least {s.min_rows}")
    if meta["offgrid_frac"] > s.max_offgrid_frac:
        out.append(f"{meta['offgrid_frac']:.0%} of timestamps are off the grid "
                   f"(limit {s.max_offgrid_frac:.0%})")
    return out


def warning(s: Strategy) -> str | None:
    """Text the UI must show next to this strategy."""
    if s.status == "supported":
        return None
    return {
        "baseline": "Baseline: no better model has been proven on held-out series.",
        "experimental": "Experimental: mixed held-out evidence, not proven better than the baseline.",
        "not_supported": "NOT SUPPORTED: worse than the baseline on held-out series (see evidence).",
    }[s.status]


# ---------- save / load (immutable versions) ----------

def strategy_dir(strategy_id: str, version: int, base: str | Path = STRATEGY_BASE) -> Path:
    return Path(base) / strategy_id / f"v{version}"


def save_strategy(s: Strategy, base: str | Path = STRATEGY_BASE) -> Path:
    """Write <base>/<id>/v<version>/strategy.json atomically. A version is never overwritten."""
    problems = validate_strategy(s)
    if problems:
        raise ValueError("; ".join(problems))
    d = strategy_dir(s.strategy_id, s.version, base)
    d.parent.mkdir(parents=True, exist_ok=True)
    d.mkdir(exist_ok=False)
    path = d / "strategy.json"
    tmp = d / "strategy.json.tmp"
    tmp.write_text(json.dumps({**asdict(s), "recipe_hash": recipe_hash(s)}, indent=2),
                   encoding="utf-8")
    tmp.replace(path)
    return path


def load_strategy(path: str | Path) -> Strategy:
    """Read a strategy and check it: unknown fields, a changed recipe or an invalid recipe
    raise ValueError (nothing is silently repaired)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    recorded = data.pop("recipe_hash", None)
    try:
        s = Strategy(**data)
    except TypeError as e:
        raise ValueError(f"{path}: {e}") from e
    if recorded != recipe_hash(s):
        raise ValueError(f"{path}: recipe does not match the recorded hash")
    problems = validate_strategy(s)
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    return s


def list_strategies(base: str | Path = STRATEGY_BASE) -> list[Strategy]:
    """All saved strategies, sorted. A corrupt file raises (never skipped silently)."""
    base = Path(base)
    if not base.exists():
        return []
    return [load_strategy(p) for p in sorted(base.glob("*/v*/strategy.json"))]


# ---------- evidence from the generalization experiment ----------

def _num(x) -> float | None:
    return None if x is None or pd.isna(x) else float(x)


def evidence_from_split_dir(split_dir: str | Path, model: str, policy: str = "A") -> dict:
    """Evidence read from the saved selection_*/ and holdout_*/ results (never typed by hand)."""
    d = Path(split_dir)
    split = json.loads((d / "split.json").read_text(encoding="utf-8"))
    ev: dict = {"split_sha256": split["sha256"], "model": model, "policy": policy}
    for group in ("selection", "holdout"):
        runs = sorted(p for p in d.glob(f"{group}_*") if p.is_dir())
        if not runs:
            ev[group] = None
            continue
        run = runs[-1]
        pooled = pd.read_csv(run / "pooled.csv")
        sub = pooled[(pooled["policy"] == policy) & (pooled["model"] == model)
                     & pooled["subset"].isin(["real", "no_tweets"])]
        entry: dict = {"run": run.name, "verdict": None, "pooled": {
            r.subset: {"n_windows": int(r.n_windows), "f1": _num(r.f1),
                       "false_alarms_per_day": _num(r.false_alarms_per_day)}
            for r in sub.itertuples()}}
        vp = run / "verdict.csv"
        if vp.exists():
            v = pd.read_csv(vp)
            row = v[(v["policy"] == policy) & (v["model"] == model)]
            if len(row):
                entry["verdict"] = str(row.iloc[0]["verdict"])
        ev[group] = entry
    return ev


def status_from_evidence(evidence: dict) -> str:
    """Holdout verdict decides: supported / mixed / not supported. No holdout -> experimental."""
    hold = evidence.get("holdout") or {}
    return {"supported": "supported", "mixed": "experimental",
            "not supported": "not_supported"}.get(hold.get("verdict"), "experimental")


def make_builtin_strategies(split_dir: str | Path) -> list[Strategy]:
    """The two recipes evaluated in the generalization experiment, with evidence from its files.
    Config source: the frozen nab10_v1 config (zscore pct 97; iforest n_estimators 400, pct 99.9)."""
    common = {"alert_policy": dict(ALERT_POLICY), "layout": dict(LAYOUT),
              "feature_cfg": copy.deepcopy(FEATURE_CFG)}
    ev_z = evidence_from_split_dir(split_dir, "zscore")
    ev_i = evidence_from_split_dir(split_dir, "iforest")
    return [
        Strategy(strategy_id="adapt_zscore", version=1,
                 detector={"model": "zscore", "params": {}}, percentile=97.0,
                 status="baseline", evidence=ev_z, **common),
        Strategy(strategy_id="adapt_iforest", version=1,
                 detector={"model": "iforest", "params": {"n_estimators": 400}},
                 percentile=99.9, status=status_from_evidence(ev_i), evidence=ev_i, **common),
    ]