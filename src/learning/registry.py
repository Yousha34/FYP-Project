from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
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


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact_hashes(vdir: str | Path) -> dict[str, str]:
    return {p.name: _sha(p) for p in sorted(Path(vdir).glob("*.joblib"))}


def save_version(run_dir: str | Path, version: int, models: dict, meta: dict) -> Path:
    """One folder per version: one <series>.joblib per series + meta.json (with artifact hashes)."""
    d = version_dir(run_dir, version)
    d.mkdir(parents=True, exist_ok=False)
    for key, det in models.items():
        joblib.dump(det, d / f"{slug(key)}.joblib")
    meta = {**meta, "artifacts": artifact_hashes(d)}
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

ACTIVE_LOG = "active_log.jsonl"
REQUIRED_EVIDENCE = ("passed", "reason", "validation_chunk")


class RegistryError(Exception):
    """A version, hash, evidence or log problem. Always raised before active.txt changes."""


def verify_version(run_dir: str | Path, version: int) -> list[str]:
    """Why this version cannot be trusted (empty list = artifacts match their recorded hashes)."""
    d = version_dir(run_dir, version)
    if not d.is_dir():
        return [f"v{version} does not exist"]
    try:
        meta = read_meta(run_dir, version)
    except (OSError, json.JSONDecodeError) as e:
        return [f"meta.json of v{version} is unreadable: {e}"]
    recorded = meta.get("artifacts")
    if not recorded:
        return [f"v{version} has no recorded artifact hashes (legacy version)"]
    actual = artifact_hashes(d)
    problems = []
    for name, digest in recorded.items():
        if name not in actual:
            problems.append(f"{name} is missing")
        elif actual[name] != digest:
            problems.append(f"{name} changed after it was saved")
    problems += [f"{name} was never recorded" for name in sorted(set(actual) - set(recorded))]
    return problems


def read_active_log(run_dir: str | Path) -> list[dict]:
    p = Path(run_dir) / ACTIVE_LOG
    if not p.exists():
        return []
    out = []
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise RegistryError(f"{ACTIVE_LOG} line {i} is corrupt") from e
    return out


def activate(run_dir: str | Path, version: int, *, action: str, reason: str,
             evidence: dict | None = None) -> None:
    """Point active.txt at `version` (atomic), then append one line to the log."""
    previous = read_active(run_dir)
    p = Path(run_dir) / "active.txt"
    tmp = p.with_name("active.txt.tmp")
    tmp.write_text(f"v{version}\n", encoding="utf-8")
    tmp.replace(p)
    entry = {"time": datetime.now(UTC).isoformat(), "action": action, "from": previous,
             "to": version, "reason": reason, "evidence": jsonable(evidence) if evidence else None}
    with (Path(run_dir) / ACTIVE_LOG).open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def promote_version(run_dir: str | Path, version: int, evidence: dict) -> None:
    """Make `version` active, only with passing evidence measured on chunks that were NOT
    used to train it. Any failed condition raises and leaves active.txt untouched."""
    if version not in list_versions(run_dir):
        raise RegistryError(f"v{version} does not exist")
    if read_active(run_dir) == version:
        raise RegistryError(f"v{version} is already active")
    problems = verify_version(run_dir, version)
    if problems:
        raise RegistryError("; ".join(problems))
    missing = [k for k in REQUIRED_EVIDENCE if k not in evidence]
    if missing:
        raise RegistryError(f"evidence is missing {missing}")
    if evidence["passed"] is not True:
        raise RegistryError("the promotion criteria were not met")
    if not str(evidence["reason"]).strip():
        raise RegistryError("evidence needs a reason")
    n_train = read_meta(run_dir, version).get("n_train_chunks")
    if n_train is None:
        raise RegistryError("this version has no recorded training chunks, so the separation "
                            "of validation data cannot be checked")
    if int(evidence["validation_chunk"]) <= int(n_train):
        raise RegistryError(f"validation chunk C{evidence['validation_chunk']} overlaps the "
                            f"training chunks C1-C{n_train}")
    activate(run_dir, version, action="promote", reason=str(evidence["reason"]),
             evidence=evidence)


def rollback_active(run_dir: str | Path, version: int, reason: str) -> None:
    """Restore an earlier champion. Changes only the active reference; deletes nothing."""
    if not reason.strip():
        raise ValueError("a rollback needs a reason")
    if version not in list_versions(run_dir):
        raise RegistryError(f"v{version} does not exist")
    current = read_active(run_dir)
    if current is None:
        raise RegistryError("there is no active version to roll back from")
    if version == current:
        raise RegistryError(f"v{version} is already active")
    problems = verify_version(run_dir, version)
    if problems:
        raise RegistryError("; ".join(problems))
    was_active = {e["to"] for e in read_active_log(run_dir)}
    if not (read_meta(run_dir, version).get("became_champion") or version in was_active):
        raise RegistryError(f"v{version} was never a champion, so it is not a rollback target")
    activate(run_dir, version, action="rollback", reason=reason)


def check_lineage(run_dir: str | Path) -> list[str]:
    """Parent chain and active pointer consistency (empty list = consistent)."""
    versions = list_versions(run_dir)
    problems = []
    for v in versions:
        try:
            parent = read_meta(run_dir, v).get("parent_version")
        except (OSError, json.JSONDecodeError):
            problems.append(f"v{v}: meta.json is unreadable")
            continue
        if parent is not None and (parent not in versions or parent >= v):
            problems.append(f"v{v}: parent v{parent} is missing or not older")
    log = read_active_log(run_dir)
    if log and log[-1]["to"] != read_active(run_dir):
        problems.append("active.txt does not match the last logged change")
    problems += [f"log points at missing v{e['to']}" for e in log if e["to"] not in versions]
    return problems


def lineage_table(run_dir: str | Path) -> pd.DataFrame:
    active = read_active(run_dir)
    log = read_active_log(run_dir)
    rolled_back = {e["from"] for e in log if e["action"] == "rollback"}
    rows = []
    for v in list_versions(run_dir):
        m = read_meta(run_dir, v)
        fb = m.get("feedback") or {}
        if v == active:
            state = "active"
        elif v in rolled_back:
            state = "rolled back"
        else:
            state = "was champion" if m.get("became_champion") else "not promoted"
        rows.append({"version": v, "parent_version": m.get("parent_version"),
                     "decision": m.get("decision"), "state": state,
                     "trained_on": m.get("trained_on_chunks"),
                     "feedback_id": fb.get("feedback_id"),
                     "evaluation_id": fb.get("evaluation_id"),
                     "labels_sha256": fb.get("labels_sha256"), "reason": m.get("reason")})
    return pd.DataFrame(rows, columns=["version", "parent_version", "decision", "state",
                                       "trained_on", "feedback_id", "evaluation_id",
                                       "labels_sha256", "reason"])