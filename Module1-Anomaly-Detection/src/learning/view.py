from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.learning.registry import list_versions, read_active, read_meta

DISPLAY_COLUMNS = [
    "round", "decision", "champion_version", "train_chunks", "gate_chunk", "report_chunk",
    "windows", "caught", "missed", "false_alarms", "f1", "false_alarms_per_day",
    "alerts_per_day", "reason",
]


def _f(x, nd: int = 3) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.{nd}f}"


def history_display(history: pd.DataFrame) -> pd.DataFrame:
    """History table with the columns a person needs (one row per round)."""
    return history[[c for c in DISPLAY_COLUMNS if c in history.columns]]


def learning_headline(history: pd.DataFrame) -> str:
    """One honest sentence about a finished run. Shown only after a run exists."""
    if history.empty:
        return "No rounds yet."
    last_v = int(history["champion_version"].iloc[-1])
    later = history.iloc[1:]
    n_acc = int((later["decision"] == "accepted").sum())
    n_tot = len(later)
    if history["labelled_series"].max() == 0:
        return (f"No labels: accuracy cannot be computed. Final champion is v{last_v}; "
                f"{n_acc} of {n_tot} challengers were accepted by the UNVERIFIED "
                "flagged-rate gate.")
    f1s = " → ".join(f"R{int(r)} {_f(f)}" for r, f in zip(history["round"], history["f1"],
                                                          strict=True))
    first, last = history["f1"].iloc[0], history["f1"].iloc[-1]
    if pd.isna(first) or pd.isna(last):
        trend = ("F1 is undefined in some rounds (no alerts, or no real windows in that "
                 "report chunk)")
    elif last > first + 1e-9:
        trend = "F1 went up"
    elif last < first - 1e-9:
        trend = "F1 went down"
    else:
        trend = "F1 did not change"
    return (f"Report F1 by round: {f1s}. {trend}. Final champion v{last_v} "
            f"({n_acc} of {n_tot} challengers accepted). Each round is reported on a different "
            "chunk, so read this as a trend, not proof.")


def registry_table(run_dir: str | Path) -> pd.DataFrame:
    """One row per saved model version of a learning run (ACTIVE marks the final champion)."""
    active = read_active(run_dir)
    rows = []
    for v in list_versions(run_dir):
        m = read_meta(run_dir, v)
        rows.append({
            "version": f"v{v}",
            "status": "ACTIVE (champion)" if v == active else "",
            "trained_on": m.get("trained_on_chunks"),
            "decision": m.get("decision"),
            "became_champion": m.get("became_champion"),
            "series": len(m.get("series", [])),
            "reason": m.get("reason"),
        })
    return pd.DataFrame(rows, columns=["version", "status", "trained_on", "decision",
                                       "became_champion", "series", "reason"])


def per_series_table(detail: dict, round_no: int) -> pd.DataFrame:
    """Report-chunk result of each series for one round (from rounds.json)."""
    r = next((x for x in detail["rounds"] if x["round"] == round_no), None)
    if r is None:
        raise KeyError(f"round {round_no} not found")
    rows = []
    for key, m in r["report"].items():
        if "n_windows" in m:
            rows.append({"series": key, "labelled": True, "windows": m["n_windows"],
                         "caught": m["n_detected"], "missed": m["n_windows"] - m["n_detected"],
                         "false_alarms": m["n_false_alarms"], "f1": m["f1"],
                         "alerts": m["n_alerts"]})
        else:
            rows.append({"series": key, "labelled": False, "windows": None, "caught": None,
                         "missed": None, "false_alarms": None, "f1": None,
                         "alerts": m["n_alerts"]})
    return pd.DataFrame(rows, columns=["series", "labelled", "windows", "caught", "missed",
                                       "false_alarms", "f1", "alerts"])