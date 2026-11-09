from __future__ import annotations

import streamlit as st

from src.dashboard.common import SELECTION_KEY, run_explore
from src.dashboard.explore_logic import (
    MODELS,
    default_alert_settings,
    default_settings,
    display_window_table,
    load_chosen,
    pooled_table,
    window_matrix,
)
from src.dashboard.plots import comparison_bars, detection_figure
from src.datasets.registry import list_nab_series

st.title("Compare models")
st.warning("Validation part only. Same series, same alert rules; each model has its own "
           "threshold percentile.")

sel = st.session_state.get(SELECTION_KEY)
if sel is None:
    st.info("Pick a dataset and series on the Data page first.")
    st.stop()

chosen = load_chosen()
alert_defaults = default_alert_settings(chosen)

if sel["dataset_id"] == "nab":
    options = list_nab_series(sel["root"], min_windows=1)["key"].tolist()
    if sel["key"] not in options:
        options = [sel["key"], *options]
else:
    options = [sel["key"]]
keys = st.multiselect("Series to include (pooled)", options, default=[sel["key"]])

cols = st.columns(4)
pcts = {}
for col, mdl in zip(cols, MODELS, strict=True):
    start = float(default_settings(mdl, chosen)["pct"])
    pcts[mdl] = col.slider(f"{mdl} percentile", 90.0, 99.99, min(max(start, 90.0), 99.99), 0.05,
                           key=f"cmp_pct_{mdl}")
a1, a2, a3 = st.columns(3)
k = a1.slider("Persistence k", 1, 5, int(alert_defaults["k"]), key="cmp_k")
n = a2.slider("Persistence n", 1, 10, int(alert_defaults["n"]), key="cmp_n")
cool = int(a3.number_input("Cooldown (minutes)", 0, 240, int(alert_defaults["cooldown_minutes"]),
                           5, key="cmp_cool"))
if k > n:
    st.error("k must be <= n")
    st.stop()
st.caption("Model parameters stay at the starting values (frozen NAB tuning if present). "
           "Change them one model at a time on the Explore page.")

if st.button("Run comparison", disabled=not keys):
    bundles = {mdl: {} for mdl in MODELS}
    tasks = [(mdl, key) for mdl in MODELS for key in keys]
    bar = st.progress(0.0)
    try:
        for i, (mdl, key) in enumerate(tasks):
            bar.progress(i / len(tasks), text=f"{mdl}: {key}")
            params = default_settings(mdl, chosen)["params"]
            bundles[mdl][key] = run_explore(sel["root"], key, mdl,
                                            tuple(sorted(params.items())), pcts[mdl], k, n, cool)
    except Exception as exc:  # noqa: BLE001 - show any problem to the user
        st.error(f"Run failed: {exc}")
        st.stop()
    bar.empty()
    st.session_state["cmp_result"] = {"bundles": bundles, "keys": list(keys)}

res = st.session_state.get("cmp_result")
if res is None:
    st.info("Choose series and press 'Run comparison'.")
    st.stop()

bundles, keys = res["bundles"], res["keys"]
table = pooled_table({mdl: [bundles[mdl][key]["result"] for key in keys] for mdl in MODELS})

st.subheader(f"Pooled over {len(keys)} series (validation)")
st.dataframe(table.round(3), width="stretch")
if table["labelled"].max() == 0:
    st.info("None of these series has labels: only alert counts are available.")
else:
    st.caption("Accuracy columns pool the labelled series (summed counts). 'alerts' and "
               "'alerts_per_day' cover all chosen series. Few windows means a noisy result: "
               "one window moves recall a lot.")
    if table["windows"].fillna(0).max() > 0:
        st.plotly_chart(comparison_bars(table), width="stretch")
st.download_button("Download table CSV", table.to_csv(index=False), "comparison.csv", "text/csv")

st.divider()
st.subheader("Detail for one series")
key = st.selectbox("Series", keys)
one = {mdl: bundles[mdl][key] for mdl in MODELS}
if one["zscore"]["result"]["labelled"]:
    st.caption("Each real window, per model:")
    mx = window_matrix(one)
    if mx.empty:
        st.info("No real windows in the validation part of this series.")
    else:
        st.dataframe(mx, width="stretch")
    st.caption("False alarms per model: " + ", ".join(
        f"{mdl} {len(one[mdl]['false_alarms'])}" for mdl in MODELS))
else:
    st.caption("Alerts per model: " + ", ".join(
        f"{mdl} {one[mdl]['result']['metrics']['n_alerts']}" for mdl in MODELS))

pick = st.selectbox("Show graph for model", MODELS, index=1)
st.plotly_chart(detection_figure(one[pick]), width="stretch")
if one[pick]["result"]["labelled"]:
    st.dataframe(display_window_table(one[pick]["window_table"]), width="stretch")