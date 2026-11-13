from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from src.dashboard.common import SELECTION_KEY, load_data, render_banner, validate_bytes
from src.dashboard.plots import parts_table, series_figure
from src.datasets.registry import list_datasets, list_nab_series, list_uploads
from src.datasets.upload import save_upload
from src.evaluation.summary import data_summary

st.title("Data")
tab_choose, tab_upload = st.tabs(["Choose data", "Upload CSV"])

with tab_choose:
    datasets = list_datasets()
    if not datasets:
        st.warning("No datasets yet. Clone NAB into data/raw/NAB, or upload a CSV.")
    else:
        ids = [d["dataset_id"] for d in datasets]
        ds_id = st.selectbox("Dataset", ids)
        ds = next(d for d in datasets if d["dataset_id"] == ds_id)
        key = None
        if ds["kind"] == "nab":
            table = list_nab_series(ds["root"])
            cats = sorted(table["category"].unique())
            chosen = st.multiselect("Categories", cats, default=cats)
            only = st.checkbox("Only series with at least 1 real window", value=True)
            table = table[table["category"].isin(chosen)]
            if only:
                table = table[table["n_windows"] >= 1]
            if table.empty:
                st.info("No series match these filters.")
            else:
                counts = dict(zip(table["key"], table["n_windows"], strict=True))
                key = st.selectbox("Series", list(counts),
                                   format_func=lambda k: f"{k}  ({counts[k]} windows)")
        else:
            key = {m["name"]: m["key"] for m in list_uploads()}[ds_id]
            st.caption(f"Uploaded series: {key}")
        if key:
            st.session_state[SELECTION_KEY] = {"dataset_id": ds_id, "root": ds["root"],
                                               "key": key}
        else:
            st.session_state.pop(SELECTION_KEY, None)

with tab_upload:
    st.caption("Series CSV needs columns timestamp,value. Labels are optional: a 'label' "
               "column (0/1) in the same CSV, or a second CSV with columns start,end. "
               "Without labels you can still see detections, but no accuracy numbers.")
    name = st.text_input("Dataset name (letters, digits, _ or -)")
    f_series = st.file_uploader("Series CSV", type="csv", key="up_series")
    f_windows = st.file_uploader("Windows CSV (optional)", type="csv", key="up_windows")
    if f_series is not None:
        w_bytes = f_windows.getvalue() if f_windows is not None else None
        rep = validate_bytes(f_series.getvalue(), w_bytes)
        for e in rep["errors"]:
            st.error(e)
        for w in rep["warnings"]:
            st.warning(w)
        if rep["ok"]:
            st.success("File is valid.")
            st.json(rep["info"])
            if st.button("Save dataset", disabled=not name):
                try:
                    with tempfile.TemporaryDirectory() as d:
                        sp = Path(d) / "series.csv"
                        sp.write_bytes(f_series.getvalue())
                        wp = None
                        if w_bytes is not None:
                            wp = Path(d) / "windows.csv"
                            wp.write_bytes(w_bytes)
                        save_upload(name, sp, wp)
                    load_data.clear()
                    st.success(f"Saved as '{name}'. Open 'Choose data' and pick it.")
                except (ValueError, FileExistsError) as exc:
                    st.error(str(exc))

sel = st.session_state.get(SELECTION_KEY)
if sel is None:
    st.info("Choose a dataset and series above.")
    st.stop()

try:
    df, windows, labelled = load_data(sel["root"], sel["key"])
    summary = data_summary(df, windows, labelled)
except Exception as exc:  # noqa: BLE001 - show any loading problem to the user
    st.error(f"Could not load this series: {exc}")
    st.stop()

st.divider()
render_banner(sel, summary)

st.subheader("Whole series")
st.plotly_chart(series_figure(df, windows, summary), width="stretch")
st.caption("Blue = train (model learns normal), yellow = validation (tuning), purple = test "
           "(final result only). Red = real anomaly windows. Grey marks = gaps (not scored).")

st.subheader("Parts")
st.dataframe(parts_table(summary), width="stretch")
st.caption("'crossing_edge' = windows that cross a split edge; they are not evaluated.")

if labelled:
    with st.expander(f"Real anomaly windows ({len(windows)})"):
        st.dataframe(pd.DataFrame(windows, columns=["start", "end"]), width="stretch")
else:
    st.info("This series has no labels, so real anomalies are unknown.")

with st.expander("Data table"):
    st.caption(f"{summary['gap_rows']} gap rows (not scored), "
               f"{summary['interpolated_rows']} interpolated rows.")
    st.dataframe(df, height=300, width="stretch")
    st.download_button("Download cleaned series CSV", df.reset_index().to_csv(index=False),
                       "series_clean.csv", "text/csv")