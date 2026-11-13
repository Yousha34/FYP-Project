from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.dashboard.common import SELECTION_KEY  # noqa: E402
from src.dashboard.predictions_logic import (  # noqa: E402
    compatibility,
    evaluation_kind,
    history_table,
    list_series,
    metric_rows,
    prediction_figure,
    provenance_rows,
    storm_warning,
    strategy_label,
)
from src.pipeline import NAB_ROOT  # noqa: E402
from src.predictions.evaluation import evaluate_from_nab  # noqa: E402
from src.predictions.service import IncompatibleSeries, predict_series  # noqa: E402
from src.predictions.store import PredictionStore, StoreError  # noqa: E402
from src.predictions.strategy import STRATEGY_BASE, list_strategies  # noqa: E402

NOT_VALIDATED = ("Not validated. This prediction was made without looking at any labels. "
                 "It only becomes an accuracy result after labels are attached "
                 "(Evaluation section below).")
KIND_TEXT = {
    "unlabelled": (
        "warning",
        (
            "Not validated: no labels were available for this series, so there "
            "is no accuracy. Only what the detector produced is shown."
        ),
    ),
    "labelled_empty": (
        "info",
        (
            "Labels were attached and contain no real anomaly windows for "
            "this series. Recall is undefined and every alert counts as a false "
            "alarm."
        ),
    ),
    "labelled_none_in_period": (
        "info",
        (
            "Labels were attached, but none of their windows lie "
            "inside the scored period. Recall is undefined."
        ),
    ),
}
FEW_WINDOWS = 10


def render_one_evaluation(store: PredictionStore, pred, ev, expanded: bool) -> None:
    with st.expander(f"Evaluation {ev.evaluation_id}", expanded=expanded):
        st.code(ev.evaluation_id, language=None)
        kind = evaluation_kind(ev)
        if kind in KIND_TEXT:
            level, text = KIND_TEXT[kind]
            getattr(st, level)(text)
        else:
            st.caption("Measured against the attached labels (ground truth), after the "
                       "prediction was saved.")
        st.dataframe(metric_rows(ev), hide_index=True, width="stretch")
        n = ev.metrics.get("n_windows")
        if ev.labelled and n and n < FEW_WINDOWS:
            st.caption(f"Only {n} real window(s): one window moves recall a lot.")
        st.caption("Where these numbers come from:")
        st.dataframe(provenance_rows(ev, pred), hide_index=True, width="stretch")
        if ev.labelled:
            try:
                wt = store.read_evaluation_table(pred.prediction_id, ev.evaluation_id,
                                                 "window_table")
                fa = store.read_evaluation_table(pred.prediction_id, ev.evaluation_id,
                                                 "false_alarms")
            except StoreError as e:
                st.error(f"Saved evaluation tables cannot be read: {e}")
                return
            st.subheader("Real windows: caught or missed")
            st.dataframe(wt, width="stretch") if len(wt) else st.caption("No real windows.")
            st.subheader("False alarms")
            st.dataframe(fa, width="stretch") if len(fa) else st.caption("No false alarms.")


def render_evaluations(store: PredictionStore, pred, root: str, ns: str) -> None:
    st.divider()
    st.subheader("Evaluation (labels attached after the prediction)")
    st.caption("Labels are read only here, after the prediction was saved. The prediction "
               "itself is never changed; new labels create a new evaluation.")
    if st.button("Attach labels from this dataset", key=f"{ns}_attach"):
        try:
            before = len(store.list_evaluations(pred.prediction_id))
            evaluate_from_nab(pred.prediction_id, root, store=store)
            after = len(store.list_evaluations(pred.prediction_id))
            st.success("Evaluation saved." if after > before
                       else "These labels were already evaluated for this prediction.")
        except Exception as e:  # noqa: BLE001 - an evaluation failure must be visible
            st.error(f"Evaluation failed: {type(e).__name__}: {e}")
    try:
        evals = store.list_evaluations(pred.prediction_id)
    except StoreError as e:
        st.error(f"Evaluations cannot be read: {e}")
        return
    if not evals:
        st.info("No labels attached yet: this prediction is still not validated.")
        return
    for i, ev in enumerate(evals):
        render_one_evaluation(store, pred, ev, expanded=i == len(evals) - 1)


def render_prediction(store: PredictionStore, pid: str, ns: str, root: str) -> None:
    """Show a SAVED prediction. Reads files only; never runs a model."""
    try:
        rec = store.read_prediction(pid)
    except StoreError as e:
        st.error(f"Cannot open prediction {pid}: {e}")
        return
    st.caption("Prediction ID (immutable)")
    st.code(rec.prediction_id, language=None)
    st.warning(NOT_VALIDATED)
    if rec.status == "failed":
        st.error(f"This prediction failed: {rec.error}")
        return
    if rec.status != "completed":
        st.warning("This prediction never finished (status 'created'). It has no results.")
        return
    d = rec.details
    facts = {
        "series": rec.series_key, "model": d.get("model"),
        "strategy": f"{rec.strategy_id} v{rec.strategy_version} ({d.get('strategy_status')})",
        "strategy hash": rec.strategy_hash[:16] + "...", "execution policy": rec.execution_policy,
        "input sha256": rec.input_sha256[:16] + "...", "threshold": f"{d.get('threshold'):.4g}",
        "scored points": d.get("n_eval_rows"), "scored from": d.get("eval_start"),
        "scored to": d.get("eval_end"), "alerts": d.get("n_alerts"),
        "alerts per day": f"{d.get('alerts_per_day', 0):.2f}", "created": rec.created_at}
    st.dataframe(pd.DataFrame({"field": list(facts), "value": [str(v) for v in facts.values()]}),
                 hide_index=True, width="stretch")
    st.caption(d.get("region_note", ""))
    if d.get("warning"):
        st.warning(d["warning"])
    storm = storm_warning(d)
    if storm:
        st.warning(storm)
    try:
        scores, alerts = store.read_outputs(pid)
    except StoreError as e:
        st.error(f"Saved results cannot be trusted: {e}")
        return
    st.plotly_chart(prediction_figure(scores, alerts), width="stretch", key=f"{ns}_fig")
    st.subheader("Alerts (detector output, not ground truth)")
    st.dataframe(alerts, width="stretch")
    c1, c2 = st.columns(2)
    c1.download_button("Download scores CSV", scores.to_csv(index=False),
                       f"{pid}_scores.csv", "text/csv", key=f"{ns}_dl_scores")
    c2.download_button("Download alerts CSV", alerts.to_csv(index=False),
                       f"{pid}_alerts.csv", "text/csv", key=f"{ns}_dl_alerts")
    render_evaluations(store, rec, root, ns)


st.title("Predictions")
st.info(
    "A prediction is saved first. Ground-truth labels are not accessed "
    "during prediction. They can only be attached afterwards for separate evaluation."
)

sel = st.session_state.get(SELECTION_KEY) or {}
root = sel.get("root") or str(NAB_ROOT)
store = PredictionStore(st.session_state.get("pred_store_root") or "experiments/predictions")
strategy_base = st.session_state.get("pred_strategy_base") or STRATEGY_BASE

tab_new, tab_hist = st.tabs(["New prediction", "History"])

with tab_new:
    series = list_series(root)
    try:
        strategies = list_strategies(strategy_base)
    except Exception as e:  # noqa: BLE001 - a corrupt strategy file must be visible
        st.error(f"Strategies could not be loaded: {type(e).__name__}: {e}")
        strategies = []
    if not series:
        st.warning(f"No series found under {root}/data.")
    elif not strategies:
        st.warning("No strategies saved yet.")
    else:
        key = st.selectbox("Series", series, key="series_sel")
        by_label = {strategy_label(s): s for s in strategies}
        label = st.selectbox("Strategy (version pinned)", list(by_label), key="strategy_sel")
        chosen = by_label[label]
        problems = compatibility(root, key, strategies)[label]
        if chosen.status != "supported":
            st.warning(f"Strategy status: {chosen.status}. See its evidence before relying on it.")
        if problems:
            st.error("This strategy cannot run on this series: " + "; ".join(problems))
        if st.button("Create prediction", key="create_prediction", disabled=bool(problems)):
            try:
                rec = predict_series(root, key, chosen, store=store,
                                     dataset_id=sel.get("dataset_id", "nab"))
                st.session_state["pred_last"] = rec.prediction_id
            except IncompatibleSeries as e:
                st.error(f"Not run: {e}")
            except Exception as e:  # noqa: BLE001 - storage problems must be visible too
                st.error(f"Prediction could not be saved: {type(e).__name__}: {e}")
    last = st.session_state.get("pred_last")
    if last:
        st.divider()
        render_prediction(store, last, "new", root)

with tab_hist:
    try:
        hist = history_table(store)
    except StoreError as e:
        st.error(f"History cannot be read: {e}")
        hist = None
    if hist is not None:
        if hist.empty:
            st.info("No predictions saved yet.")
        else:
            st.dataframe(hist, hide_index=True, width="stretch")
            pick = st.selectbox("Open a saved prediction", hist["prediction_id"].tolist(),
                                key="history_sel")
            render_prediction(store, pick, "hist", root)