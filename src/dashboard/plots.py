from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PART_COLORS = {"train": "#3498db", "val": "#f1c40f", "test": "#9b59b6"}


def _dt(ts):
    return pd.Timestamp(ts).to_pydatetime()


def parts_table(summary: dict) -> pd.DataFrame:
    """Train/val/test rows and window counts (None when unlabelled)."""
    lab = summary["labelled"]
    rows = []
    for name, p in summary["parts"].items():
        rows.append({
            "part": name, "from": p["start"], "to": p["end"], "rows": p["rows"],
            "windows": p["n_windows"] if lab else None,
            "crossing_edge": p["n_boundary"] if lab else None,
        })
    return pd.DataFrame(rows, columns=["part", "from", "to", "rows", "windows", "crossing_edge"])


def series_figure(df: pd.DataFrame, windows: list, summary: dict) -> go.Figure:
    """Whole series, with train/val/test shaded, real windows red, gap rows marked."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["value"], mode="lines", name="value",
                             line={"width": 1}))
    for name, p in summary["parts"].items():
        fig.add_vrect(x0=_dt(p["start"]), x1=_dt(p["end"]), fillcolor=PART_COLORS[name],
                      opacity=0.08, line_width=0, layer="below",
                      annotation_text=name, annotation_position="top left")
    if summary["labelled"]:
        for s, e in windows:
            fig.add_vrect(x0=_dt(s), x1=_dt(e), fillcolor="red", opacity=0.3, line_width=0)
    if "gap" in df and df["gap"].any():
        gaps = df[df["gap"]]
        fig.add_trace(go.Scatter(
            x=gaps.index, y=[df["value"].min()] * len(gaps), mode="markers",
            name="gap (not scored)", marker={"color": "grey", "symbol": "line-ns", "size": 8}))
    fig.update_layout(height=450, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                      title="Whole series: train | validation | test (red = real anomaly windows)")
    return fig

KIND_STYLE = {
    "true": ("alert inside a real window", "#27ae60", "circle"),
    "false": ("false alarm", "#e67e22", "x"),
    "n/a": ("alert (no labels)", "#2980b9", "circle"),
}


def _legend_dummy(fig: go.Figure, name: str, color: str) -> None:
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=name,
                             marker={"color": color, "symbol": "square", "size": 10}))


def detection_figure(b: dict) -> go.Figure:
    """Validation part: value, real windows (green = CAUGHT, red = MISSED), our alerts
    (green dot = inside a real window, orange x = false alarm)."""
    v = b["val"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=v.index, y=v["value"], mode="lines", name="value",
                             line={"width": 1}))
    wt = b["window_table"]
    for row in wt.itertuples():
        fig.add_vrect(x0=_dt(row.window_start), x1=_dt(row.window_end), opacity=0.25,
                      fillcolor="#27ae60" if row.detected else "#c0392b", line_width=0)
    if len(wt):
        if wt["detected"].any():
            _legend_dummy(fig, "real window: CAUGHT", "#27ae60")
        if (~wt["detected"]).any():
            _legend_dummy(fig, "real window: MISSED", "#c0392b")
    al = b["alerts"]
    for kind, (name, color, symbol) in KIND_STYLE.items():
        sub = al[al["kind"] == kind]
        if sub.empty:
            continue
        t = pd.DatetimeIndex(sub["time"])
        fig.add_trace(go.Scatter(
            x=t, y=v["value"].reindex(t).to_numpy(), mode="markers", name=name,
            marker={"color": color, "symbol": symbol, "size": 9},
            text=[f"{s}, score {sc:.2f}" for s, sc in zip(sub["severity"], sub["score"],
                                                           strict=True)]))
    if "gap" in v and v["gap"].any():
        gaps = v[v["gap"]]
        fig.add_trace(go.Scatter(
            x=gaps.index, y=[v["value"].min()] * len(gaps), mode="markers",
            name="gap (not scored)", marker={"color": "grey", "symbol": "line-ns", "size": 8}))
    fig.update_layout(height=430, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                      title="Validation part: real windows vs our alerts")
    return fig


def score_figure(b: dict) -> go.Figure:
    scores = b["result"]["scores"]
    fig = go.Figure(go.Scatter(x=scores.index, y=scores.to_numpy(), mode="lines",
                               name="score", line={"width": 1}))
    fig.add_hline(y=b["result"]["threshold"], line_dash="dash", annotation_text="threshold")
    fig.update_layout(height=250, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                      title="Anomaly score (above the dashed line = flagged)")
    return fig


def comparison_bars(table: pd.DataFrame) -> go.Figure:
    """Caught / missed / false alarms per model (only models with real windows)."""
    t = table[table["windows"].fillna(0) > 0]
    fig = go.Figure()
    for col, name, color in (("caught", "caught", "#27ae60"), ("missed", "missed", "#c0392b"),
                             ("false_alarms", "false alarms", "#e67e22")):
        fig.add_trace(go.Bar(x=t["model"], y=t[col], name=name, marker_color=color))
    fig.update_layout(barmode="group", height=320, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                      title="Real windows caught / missed, and false alarms")
    return fig

def history_figure(history: pd.DataFrame) -> go.Figure:
    """Per round (champion's result on that round's report chunk).
    Labelled: F1 and recall on top, false alarms/day below. Unlabelled: alerts/day only."""
    x = [f"R{int(r)} {d}" for r, d in zip(history["round"], history["decision"], strict=True)]
    if history["labelled_series"].max() > 0:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                            subplot_titles=("F1 and recall", "False alarms per day"))
        fig.add_trace(go.Scatter(x=x, y=history["f1"], mode="lines+markers", name="F1"),
                      row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=history["recall"], mode="lines+markers",
                                 name="recall"), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=history["false_alarms_per_day"], mode="lines+markers",
                                 name="false alarms/day", line={"color": "#e67e22"}),
                      row=2, col=1)
        fig.update_yaxes(range=[0, 1.05], row=1, col=1)
        fig.update_layout(height=520)
    else:
        fig = go.Figure(go.Scatter(x=x, y=history["alerts_per_day"], mode="lines+markers",
                                   name="alerts/day"))
        fig.update_layout(height=320, title="Alerts per day (no labels, so no accuracy)")
    fig.update_layout(margin={"l": 10, "r": 10, "t": 50, "b": 10})
    return fig