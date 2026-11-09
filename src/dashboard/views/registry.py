from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.experiments import runs as exp_runs
from src.learning.registry import list_versions, read_active, read_meta
from src.learning.rounds import LEARN_BASE, list_runs
from src.learning.view import registry_table

st.title("Registry")
st.caption("Everything that was saved: final-mode experiments and learning-run model versions.")

st.subheader("Final-mode experiments")
exps = exp_runs.list_experiments()
if not exps:
    st.info("No experiment yet.")
else:
    st.dataframe([{
        "experiment": e["exp_id"], "dataset": e["dataset_id"], "series": len(e["series"]),
        "state": e["state"], "locked": e["locked"], "legacy": e.get("legacy", False),
        "config_sha256": e.get("config_sha256", ""),
    } for e in exps], width="stretch")
    st.caption("State goes created, tuned, frozen, final_done. A frozen or finished experiment "
               "cannot be tuned again; a finished one cannot be re-run.")

st.divider()
st.subheader("Learning runs and model versions")
runs = list_runs()
if not runs:
    st.info("No learning run yet (see the Learning page).")
    st.stop()

ids = [r["run_id"] for r in runs]
run_id = st.selectbox("Learning run", ids, index=len(ids) - 1)
run_dir = Path(LEARN_BASE) / run_id
active = read_active(run_dir)
st.write(f"Champion (active.txt): **v{active}**" if active else "No champion recorded.")
st.dataframe(registry_table(run_dir), width="stretch")

versions = list_versions(run_dir)
if versions:
    v = st.selectbox("Version details", versions, index=len(versions) - 1,
                     format_func=lambda x: f"v{x}")
    st.json(read_meta(run_dir, v))
st.caption(f"Files: {run_dir} (registry/v*/<series>.joblib and meta.json, history.csv, "
           "rounds.json, config.json)")