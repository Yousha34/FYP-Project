from __future__ import annotations

import streamlit as st

from src.dashboard.common import SELECTION_KEY, fmt, load_data, render_banner, run_explore
from src.dashboard.explore_logic import (
    MODELS,
    PARAM_SPECS,
    default_alert_settings,
    default_settings,
    display_window_table,
    load_chosen,
)
from src.dashboard.plots import detection_figure, score_figure
from src.evaluation.summary import data_summary

st.title("Explore")
st.warning("EXPLORE mode: validation part only. These numbers are for understanding and "
           "tuning, not a final result.")

sel = st.session_state.get(SELECTION_KEY)
if sel is None:
    st.info("Pick a dataset and series on the Data page first.")
    st.stop()

chosen = load_chosen()
alert_defaults = default_alert_settings(chosen)

sb = st.sidebar
sb.header("Settings")
model = sb.selectbox("Model", MODELS, index=1)
d = default_settings(model, chosen)
params = {}
for name, typ, lo, hi, step in PARAM_SPECS[model]:
    value = typ(d["params"].get(name, lo))
    params[name] = typ(sb.number_input(
        name, min_value=typ(lo), max_value=typ(hi), value=value, step=typ(step),
        key=f"exp_{model}_{name}"))
pct = sb.slider("Threshold percentile", 90.0, 99.99, min(max(float(d["pct"]), 90.0), 99.99),
                0.05, key=f"exp_pct_{model}")
k = sb.slider("Persistence k", 1, 5, int(alert_defaults["k"]), key="exp_k")
n = sb.slider("Persistence n", 1, 10, int(alert_defaults["n"]), key="exp_n")
cool = int(sb.number_input("Cooldown (minutes)", 0, 240, int(alert_defaults["cooldown_minutes"]),
                           5, key="exp_cool"))
sb.caption("Starting values come from the frozen NAB tuning if present; change freely here.")
if k > n:
    st.error("k must be <= n")
    st.stop()

try:
    df, windows, labelled = load_data(sel["root"], sel["key"])
    summary = data_summary(df, windows, labelled)
    b = run_explore(sel["root"], sel["key"], model, tuple(sorted(params.items())), pct, k, n,
                    cool)
except Exception as exc:  # noqa: BLE001 - show any problem to the user
    st.error(f"Could not run: {exc}")
    st.stop()

res, m = b["result"], b["result"]["metrics"]
render_banner(sel, summary, mode=f"EXPLORE / {model}", run=b["summary"])

if labelled:
    c = st.columns(6)
    c[0].metric("Real windows caught", f"{m['n_detected']}/{m['n_windows']}")
    c[1].metric("Precision", fmt(m["precision"]))
    c[2].metric("Recall", fmt(m["recall"]))
    c[3].metric("F1", fmt(m["f1"]))
    c[4].metric("False alarms/day", fmt(m["false_alarms_per_day"]))
    c[5].metric("Median delay (min)", fmt(m["delay_minutes"], 0))
else:
    c = st.columns(3)
    c[0].metric("Alerts", m["n_alerts"])
    c[1].metric("Alerts/day", fmt(m["alerts_per_day"]))
    c[2].metric("Flagged rows", fmt(m["flagged_rate"] * 100, 2) + " %")
    st.info("No labels: precision, recall and F1 cannot be computed. You can only see where "
            "the model raises alerts.")

st.caption(f"Threshold {res['threshold']:.4f} | model fitted on {res['n_train_rows']} train rows "
           f"({res['n_train_anomaly_dropped']} anomaly rows removed) | alerts: {m['n_alerts']}. "
           "NAB windows are wide, so delay is measured from the window start.")

st.plotly_chart(detection_figure(b), width="stretch")
st.plotly_chart(score_figure(b), width="stretch")

if labelled:
    st.subheader("Each real window: caught or missed")
    wt = display_window_table(b["window_table"])
    if wt.empty:
        st.info("No real windows in the validation part of this series.")
    else:
        st.dataframe(wt, width="stretch")
    st.subheader(f"False alarms ({len(b['false_alarms'])})")
    st.dataframe(b["false_alarms"], width="stretch")

st.subheader("All alerts")
st.dataframe(b["alerts"], width="stretch")

d1, d2, d3 = st.columns(3)
d1.download_button("Alerts CSV", b["alerts"].to_csv(index=False), f"alerts_{model}.csv",
                   "text/csv")
d2.download_button("Scores CSV", res["scores"].rename("score").reset_index().to_csv(index=False),
                   f"scores_{model}.csv", "text/csv")
if labelled:
    d3.download_button("Window table CSV", display_window_table(b["window_table"]).to_csv(
        index=False), f"windows_{model}.csv", "text/csv")