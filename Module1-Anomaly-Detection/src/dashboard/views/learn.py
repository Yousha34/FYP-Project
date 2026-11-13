from __future__ import annotations

import streamlit as st

from src.dashboard.common import SELECTION_KEY
from src.dashboard.explore_logic import (
    PARAM_SPECS,
    default_alert_settings,
    default_settings,
    load_chosen,
)
from src.dashboard.plots import history_figure
from src.datasets.registry import list_nab_series
from src.learning.rounds import LEARNABLE, N_CHUNKS, N_ROUNDS, list_runs, read_run, run_learning
from src.learning.view import history_display, learning_headline, per_series_table

st.title("Learning")
st.info(f"The data (first 80% of each series; the test part is never used) is cut into "
        f"{N_CHUNKS} time chunks. Round r trains a new model on chunks 1..r. From round 2 the "
        "new model (challenger) replaces the current one (champion) only if it is not worse "
        "on the next chunk. It is then reported on the chunk after that. Learning is "
        "'retrain on more past data, with a gate'; it is not guaranteed to improve.")

sel = st.session_state.get(SELECTION_KEY)

# ---------- start a new learning run ----------
with st.expander("Start a new learning run", expanded=not list_runs()):
    if sel is None:
        st.info("Pick a dataset and series on the Data page first.")
    else:
        if sel["dataset_id"] == "nab":
            options = list_nab_series(sel["root"], min_windows=1)["key"].tolist()
            if sel["key"] not in options:
                options = [sel["key"], *options]
        else:
            options = [sel["key"]]
        keys = st.multiselect("Series (pooled)", options, default=[sel["key"]], key="lrn_keys")
        chosen = load_chosen()
        model = st.selectbox("Model", LEARNABLE, key="lrn_model")
        d = default_settings(model, chosen)
        params = {}
        for name, typ, lo, hi, step in PARAM_SPECS[model]:
            params[name] = typ(st.number_input(
                name, min_value=typ(lo), max_value=typ(hi),
                value=typ(d["params"].get(name, lo)), step=typ(step),
                key=f"lrn_{model}_{name}"))
        pct = st.slider("Threshold percentile", 90.0, 99.99,
                        min(max(float(d["pct"]), 90.0), 99.99), 0.05, key=f"lrn_pct_{model}")
        a = default_alert_settings(chosen)
        c1, c2, c3 = st.columns(3)
        k = c1.slider("Persistence k", 1, 5, int(a["k"]), key="lrn_k")
        n = c2.slider("Persistence n", 1, 10, int(a["n"]), key="lrn_n")
        cool = int(c3.number_input("Cooldown (minutes)", 0, 240, int(a["cooldown_minutes"]), 5,
                                   key="lrn_cool"))
        st.caption(f"{N_ROUNDS} rounds, one model per series per round. Long series with "
                   "One-Class SVM or LOF can take a few minutes.")
        if k > n:
            st.error("k must be <= n")
        elif st.button("Run learning rounds", disabled=not keys):
            bar = st.progress(0.0)
            try:
                out = run_learning(
                    sel["root"], keys, model, params, pct,
                    alerts={"k": k, "n": n, "cooldown_minutes": cool},
                    dataset_id=sel["dataset_id"],
                    progress=lambda i, t, text: bar.progress(min(i / t, 1.0), text=text))
            except (ValueError, FileNotFoundError) as exc:
                bar.empty()
                st.error(str(exc))
                st.stop()
            bar.empty()
            st.session_state["learn_run"] = out["run_id"]
            st.rerun()

# ---------- show a saved run ----------
runs = list_runs()
if not runs:
    st.info("No learning run yet. Start one above.")
    st.stop()

ids = [r["run_id"] for r in runs]
current = st.session_state.get("learn_run", ids[-1])
run_id = st.selectbox("Learning run", ids, index=ids.index(current) if current in ids else 0,
                      format_func=lambda i: next(
                          f"{r['model']} | {len(r['series'])} series | {i}"
                          for r in runs if r["run_id"] == i))
st.session_state["learn_run"] = run_id
config, history, detail = read_run(run_id)

st.info(learning_headline(history))
c = st.columns(4)
c[0].metric("Model", config["model"])
c[1].metric("Series", len(config["series"]))
c[2].metric("Rounds", len(history))
c[3].metric("Final champion", f"v{int(history['champion_version'].iloc[-1])}")

st.subheader("History")
st.plotly_chart(history_figure(history), width="stretch")
st.caption("Each point is the current champion's result on that round's own report chunk "
           "(C3, then C4, then C5). The chunks differ, so a rise or fall is a trend, not proof. "
           "Few real windows per chunk make this noisy.")

st.subheader("Rounds: champion vs challenger")
st.dataframe(history_display(history).round(3), width="stretch")
st.caption("Round 1 has no gate: its model becomes the first champion. From round 2 the "
           "challenger needs a pooled gate F1 at least as good as the champion and at most 10% "
           "more false alarms per day. Without labels the gate is UNVERIFIED (flagged-rate "
           "band 0.1%-3%). The gate and its threshold use the same chunk; the report chunk "
           "is separate.")

with st.expander("Per series, per round"):
    rnd = st.selectbox("Round", history["round"].tolist(), key="lrn_round")
    st.dataframe(per_series_table(detail, int(rnd)), width="stretch")

with st.expander("Settings of this run"):
    st.json(config)

st.download_button("Download history CSV", history.to_csv(index=False),
                   f"{run_id}_history.csv", "text/csv")