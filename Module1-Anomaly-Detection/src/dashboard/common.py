from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from src.dashboard.explore_logic import run_bundle
from src.datasets.labels import labels_for_series
from src.datasets.upload import validate_upload
from src.loaders.nab_loader import load_series
from src.preprocessing.clean import regularize

SELECTION_KEY = "selection"  # {"dataset_id", "root", "key"}, shared by all pages


@st.cache_data(show_spinner="Loading series...")
def load_data(root: str, key: str):
    """(regularized df, windows, labelled) for one series, any dataset root."""
    r = Path(root)
    df = regularize(load_series(r / "data" / key))
    df.attrs = {}  # Streamlit cannot serialize Timedelta attrs; the dashboard does not use them
    windows, labelled = labels_for_series(r / "labels" / "combined_windows.json", key)
    return df, windows, labelled


@st.cache_data(show_spinner="Checking file...")
def validate_bytes(series_bytes: bytes, windows_bytes: bytes | None) -> dict:
    """validate_upload() on uploaded bytes; returns the report without the large '_' parts."""
    with tempfile.TemporaryDirectory() as d:
        sp = Path(d) / "series.csv"
        sp.write_bytes(series_bytes)
        wp = None
        if windows_bytes is not None:
            wp = Path(d) / "windows.csv"
            wp.write_bytes(windows_bytes)
        rep = validate_upload(sp, wp)
    return {k: v for k, v in rep.items() if not k.startswith("_")}


def render_banner(sel: dict, summary: dict, mode: str | None = None, run: dict | None = None):
    """Top-of-page summary. `run` (from summarize_run) adds the caught/missed headline."""
    line = f"**Dataset:** {sel['dataset_id']}  |  **Series:** `{sel['key']}`"
    if mode:
        line += f"  |  **Mode:** {mode}"
    st.markdown(line)
    lab = summary["labelled"]
    parts = summary["parts"]
    c = st.columns(6)
    c[0].metric("Rows", f"{summary['rows']:,}")
    c[1].metric("Interval", f"{summary['step_minutes']:g} min")
    c[2].metric("Real windows", summary["n_windows_total"] if lab else "unknown")
    c[3].metric("Windows in val / test",
                f"{parts['val']['n_windows']} / {parts['test']['n_windows']}" if lab else "n/a")
    c[4].metric("Gap rows", summary["gap_rows"])
    c[5].metric("Labels", "yes" if lab else "no")
    if run:
        st.info(run["headline"])

@st.cache_data(show_spinner="Running model on validation...")
def run_explore(root: str, key: str, model: str, params_items: tuple, pct: float, k: int,
                n: int, cool_minutes: int) -> dict:
    """Cached run_bundle(); same settings -> instant. Validation part only."""
    df, _, _ = load_data(root, key)
    return run_bundle(root, key, model, dict(params_items), pct, k, n, cool_minutes, df=df)


def fmt(x, nd: int = 3) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.{nd}f}"