from __future__ import annotations

import streamlit as st

from src.dashboard.explore_logic import series_coverage
from src.dashboard.plots import comparison_bars
from src.datasets.registry import list_datasets, list_nab_series, list_uploads
from src.experiments import runs

STATE_LABEL = {"created": "1/4 created", "tuned": "2/4 tuned (not frozen)",
               "frozen": "3/4 frozen (ready for the final test)",
               "final_done": "4/4 final test done (locked)"}
STATE_ORDER = ["created", "tuned", "frozen", "final_done"]


@st.cache_data(show_spinner="Checking windows in each part...")
def coverage(root: str, keys: tuple) -> object:
    return series_coverage(root, list(keys))


st.title("Final")
st.info("FINAL mode: tune on validation (repeat as often as you like), freeze the settings, "
        "then run the test part ONCE. After the final run nothing can be changed.")

experiments = runs.list_experiments()

# ---------- create a new experiment ----------
with st.expander("Create a new experiment", expanded=not experiments):
    datasets = list_datasets()
    if not datasets:
        st.warning("No dataset available. Add one on the Data page first.")
    else:
        ds_id = st.selectbox("Dataset", [d["dataset_id"] for d in datasets], key="fin_ds")
        ds = next(d for d in datasets if d["dataset_id"] == ds_id)
        if ds["kind"] == "nab":
            options = list_nab_series(ds["root"], min_windows=1)["key"].tolist()
        else:
            options = [m["key"] for m in list_uploads()
                       if m["name"] == ds_id and m.get("labels_source") != "none"]
        if not options:
            st.warning("This dataset has no labelled series; the final mode needs labels.")
        else:
            keys = st.multiselect("Series (labelled only)", options, key="fin_keys")
            ok = False
            if keys:
                cov = coverage(ds["root"], tuple(keys))
                st.dataframe(cov, width="stretch")
                v, t = int(cov["val_windows"].sum()), int(cov["test_windows"].sum())
                st.caption(f"Pooled real windows: validation {v}, test {t}. With so few "
                           "windows one window moves recall a lot.")
                if v == 0 or t == 0:
                    st.error("Validation or test has 0 real windows: nothing to tune or "
                             "measure. Choose different series.")
                else:
                    ok = True
            if st.button("Create experiment", disabled=not ok):
                try:
                    st.session_state["final_exp"] = runs.create_experiment(
                        ds_id, ds["root"], keys)
                    st.rerun()
                except (ValueError, FileNotFoundError) as exc:
                    st.error(str(exc))

experiments = runs.list_experiments()
if not experiments:
    st.stop()

by_id = {e["exp_id"]: e for e in experiments}
ids = list(by_id)
current = st.session_state.get("final_exp", ids[0])
exp_id = st.selectbox(
    "Experiment", ids, index=ids.index(current) if current in ids else 0,
    format_func=lambda i: f"{i}  [{STATE_LABEL[by_id[i]['state']]}]"
    + ("  (legacy, read-only)" if by_id[i].get("legacy") else ""))
st.session_state["final_exp"] = exp_id
exp = by_id[exp_id]
state = exp["state"]
legacy = bool(exp.get("legacy"))

st.progress((STATE_ORDER.index(state) + 1) / 4, text=STATE_LABEL[state])
c = st.columns(3)
c[0].metric("Dataset", exp["dataset_id"])
c[1].metric("Series", len(exp["series"]))
c[2].metric("State", state)
with st.expander("Series in this experiment"):
    st.write(exp["series"])

if legacy:
    st.success("This is the first NAB experiment (made with the command-line scripts). "
               "It is locked: it cannot be tuned or re-run from here.")
    st.caption(f"Config hash matches the recorded one: {exp['hash_ok']}")

# ---------- step 1: tune ----------
if not legacy and state in ("created", "tuned"):
    st.subheader("Step 1. Tune (validation only)")
    n_jobs = st.selectbox("Parallel workers", [1, 4], index=0,
                          help="1 is safest on Windows; 4 is faster but can crash there.")
    if st.button("Run tuning" if state == "created" else "Run tuning again"):
        try:
            with st.spinner("Running the grid on validation (this can take a few minutes)..."):
                runs.tune_experiment(exp_id, n_jobs=int(n_jobs))
            st.rerun()
        except (PermissionError, ValueError, FileNotFoundError) as exc:
            st.error(str(exc))
    tdf = runs.latest_tuning(exp_id)
    if tdf is not None:
        st.caption("Top 3 settings per model by pooled validation F1 (validation only; "
                   "ties go to the setting closest to the defaults).")
        cols = [c for c in ("model", "params", "pct", "n_windows", "n_detected", "n_alerts",
                            "precision", "recall", "f1", "false_alarms_per_day")
                if c in tdf.columns]
        st.dataframe(tdf.groupby("model", sort=True).head(3)[cols].round(3), width="stretch")
        st.write("Proposed settings:")
        st.json(runs.read_config(exp_id, "proposed"))

# ---------- step 2: freeze ----------
if not legacy and state == "tuned":
    st.subheader("Step 2. Freeze the settings")
    st.warning("Freezing writes the proposed settings to a file and records its SHA256. "
               "Tuning is closed afterwards.")
    sure = st.checkbox("I want to freeze these settings", key="fin_freeze_ok")
    if st.button("Freeze settings", disabled=not sure):
        try:
            runs.freeze_experiment(exp_id)
            st.rerun()
        except (PermissionError, ValueError) as exc:
            st.error(str(exc))

# ---------- frozen settings (any experiment that has them) ----------
if state in ("frozen", "final_done"):
    st.subheader("Frozen settings")
    chosen = runs.read_config(exp_id, "chosen")
    st.json(chosen)
    if legacy:
        st.code(exp["config_sha256"], language="text")
    else:
        meta = runs.read_meta(exp_id)
        st.code(meta["config_sha256"], language="text")
        if runs.verify_frozen(exp_id):
            st.caption(f"Frozen at {meta['frozen_at']}. The file still matches this hash.")
        else:
            st.error("The settings file no longer matches its recorded hash.")

# ---------- step 3: final test ----------
if not legacy and state == "frozen":
    st.subheader("Step 3. Run the final test (ONCE)")
    st.error("This uses the test part. It runs one time only; afterwards this experiment is "
             "locked. If you are not sure, stop here.")
    n_jobs = st.selectbox("Parallel workers", [1, 4], index=0, key="fin_jobs_final")
    sure = st.checkbox("I understand this can only be done once", key="fin_final_ok")
    if st.button("Run final test", disabled=not sure):
        try:
            with st.spinner("Running the test part..."):
                runs.run_final(exp_id, n_jobs=int(n_jobs))
            st.rerun()
        except (PermissionError, ValueError, FileNotFoundError) as exc:
            st.error(str(exc))

# ---------- results ----------
if state == "final_done":
    st.subheader("Table A: final test results")
    marker = runs.final_marker(exp_id)
    if marker:
        st.caption(f"Run once. Results folder: {marker.get('results_dir')}"
                   + (f" | done at {marker['done_at']}" if marker.get("done_at") else ""))
    res = runs.final_results(exp_id)
    if res is None:
        st.warning("Results files were not found at the recorded location.")
    else:
        per, pooled = res
        table = runs.final_display_table(pooled)
        st.dataframe(table.round(3), width="stretch")
        st.plotly_chart(comparison_bars(table), width="stretch")
        st.caption("Pooled from summed counts over all series. Few test windows: one window "
                   "moves recall a lot, so do not read small differences as proof. Window-based "
                   "precision can look high when many alerts fall in one window; read it with "
                   "false alarms/day. Delay is measured from the window start (wide windows).")
        with st.expander("Per series"):
            st.dataframe(per.round(3), width="stretch")
        d1, d2 = st.columns(2)
        d1.download_button("Download Table A CSV", table.to_csv(index=False),
                           "table_a.csv", "text/csv")
        d2.download_button("Download per-series CSV", per.to_csv(index=False),
                           "per_series.csv", "text/csv")