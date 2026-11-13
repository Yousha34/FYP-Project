# Project Blueprint

This is the current-state map of the repository, verified against `src/`, `tests/`, and saved
experiment artifacts on 2026-11-13. Source and tests are authoritative if this document drifts.
The user-facing, Roman Urdu walkthrough is in [`GUIDE.md`](./GUIDE.md); roadmap and gaps are in
[`PROJECT_VISION_BLUEPRINT.md`](./PROJECT_VISION_BLUEPRINT.md).

## 1. Project at a glance

- **Purpose:** offline time-series anomaly detection and evaluation, primarily using the NAB
  benchmark, with optional custom CSV uploads.
- **Language/runtime:** Python; Streamlit dashboard.
- **Main libraries:** pandas, NumPy, scikit-learn, Plotly, PyYAML, joblib.
- **Models:** past-only rolling Z-score, Isolation Forest, novelty LOF, and One-Class SVM.
- **Validation:** pytest and Ruff; latest run for this snapshot was 282 tests passed and Ruff
  clean (see `PROGRESS.md`).
- **Out of scope:** live/streaming monitoring, alert delivery, hosted inference, and multi-user
  transactional storage.

The Git repository root is `FYP-Project`; the application folder is
`Module1-Anomaly-Detection/`. Run app commands from that application folder. Runtime datasets,
virtual environments, experiment results, and uploads are distinct from source code; do not
treat generated outputs as implementation files.

## 2. Current dashboard and workflows

`src/dashboard/app.py` registers seven pages:

| Page | Responsibility |
|---|---|
| Data | Select NAB or upload CSV; inspect regularized series, gaps, labels, and time parts. |
| Explore | Run one detector on validation; inspect alerts and labelled metrics (if labels exist). |
| Compare | Compare four detectors on validation, optionally pooled across series. |
| Predictions | Create a saved prediction with labels hidden from inference; attach/evaluate labels afterward. |
| Final | Tune on validation, freeze/hash the config, and run one guarded test per experiment. |
| Learning | Three champion/challenger retraining rounds on the first 80% of each series. |
| Registry | Inspect final experiments, learning model versions, artifact checks, and lineage. |

Predictions and Final are separate lifecycles. Predictions use a saved strategy recipe and
per-series adaptation; Final evaluates a frozen experiment once. The feedback-decision and
apply-to-learning services exist, but the Predictions UI does not currently expose those actions
or publish a resulting learning version as a prediction strategy.

## 3. Source architecture

```text
src/
  config.py, timeutil.py          feature defaults and sampling-interval utilities
  datasets/                       label conversion, dataset registry, CSV upload validation
  loaders/                        NAB-compatible series loading
  preprocessing/                  regular grid, gap handling, chronological splits
  features/                       past-only rolling, lag, difference, and time features
  models/                          detector base/scaling and four detector implementations
  scoring/                         threshold calibration and alert construction
  evaluation/                      event metrics, summaries, window tables, false alarms
  pipeline.py                      one-series Explore/experiment run orchestration
  experiments/                     tuning/final lifecycle and grouped generalization evidence
  learning/                         chunked retraining, model artifacts, lineage, view helpers
  predictions/                      strategy, label-blind service, store, evaluation, feedback
  dashboard/                        shared UI helpers, plots, and seven Streamlit pages
tests/                              unit, regression, UI-logic, and lifecycle coverage
```

### Important module contracts

- `src/pipeline.py::run_one` is the offline evaluation path. It reads labels, fits on train,
  calibrates on validation, and evaluates validation or (only with `final=True`) test.
- `src/preprocessing/clean.py::regularize` uses a median-step time grid, interpolates gaps up
  to three missing steps, leaves larger gaps unscored, and drops/counts off-grid rows.
- `src/preprocessing/split.py` uses chronological 60/20/20 parts. Fully contained anomaly
  windows are evaluated; boundary-crossing windows and alerts inside them are excluded.
- `src/features/build.py` builds past-only rolling windows (1h, 1d), lags, differences, and
  calendar features. Windows with fewer than two samples are omitted for coarse sampling.
- `src/scoring/threshold.py` calibrates a percentile threshold; `alerts.py` applies `k/n`
  persistence, cooldown, and severity. NaN/gap scores cannot alert.
- `src/evaluation/events.py` evaluates anomaly windows (inclusive boundaries), pools from
  counts rather than averaging metric ratios, and deliberately omits accuracy metrics when
  labels are absent.
- `src/experiments/runs.py` guards the validation-tune -> config-freeze/hash -> one-time final
  test lifecycle. `nab10_v1` is legacy and read-only.
- `src/learning/rounds.py` retrains learnable detectors on successive chunks of the first 80%;
  Z-score has no fitting step and cannot be promoted through feedback learning.
- `src/predictions/strategy.py` stores immutable strategy recipes/hashes and validates 5-minute
  interval, minimum rows, and maximum off-grid fraction.
- `src/predictions/service.py::predict_series` reads values/timestamps but not labels; the
  first 30% fits, next 15% calibrates threshold, last 55% is scored.
- `src/predictions/evaluation.py` reads saved output and later labels; it never re-runs the
  detector. Labelled-empty, unlabelled, and no-window-in-scored-period states differ.
- `src/predictions/feedback.py` records eligibility/accept/reject decisions. `feedback_learning.py`
  verifies label hashes and starts a new learning run with provenance; it does not mutate old
  prediction/evaluation artifacts.
- `src/learning/registry.py` hashes new model artifacts and records active changes. Promotion
  needs passing evidence on a chunk outside training; rollback moves the active pointer only.

## 4. Data and artifacts

Expected NAB layout:

```text
data/raw/NAB/
  data/<category>/<series>.csv
  labels/combined_windows.json
```

Uploads are stored under `data/uploads/<name>/` with an NAB-like `data/` and `labels/` layout
plus `meta.json`. A series is labelled when its key exists in the label JSON, including an empty
window list; a missing key means unlabelled.

Runtime artifacts are file-based:

- `experiments/runs/<id>/`: experiment state, proposed/frozen config, tuning and final results.
- `experiments/generalization/split_v2/`: frozen split, repeated selection runs, one-time
  holdout results and `HOLDOUT_DONE`.
- `experiments/strategies/<id>/v<n>/strategy.json`: immutable strategy recipe plus recipe hash.
- `experiments/predictions/<id>/`: prediction manifest, hash-checked scores/alerts, separate
  evaluation tables/manifests, and feedback records.
- `experiments/learning/<id>/`: run config/history/rounds, per-version joblib models and metadata,
  active pointer, and append-only active history.

Files on disk are local artifacts, not a database or tamper-proof multi-user service. The
prediction store hashes its score/alert CSVs; model registry checks recorded joblib hashes.

## 5. Data and evaluation rules

1. Time is chronological; ordinary pipeline splits are 60% train, 20% validation, 20% test.
2. Where labels are available, anomaly-window rows are removed from detector training and
   validation threshold calibration uses normal rows. Unlabelled paths cannot report precision,
   recall, F1, or false alarms.
3. Prediction generation is label-blind; post-prediction evaluation is a separate record that
   references the saved alert output and label fingerprint.
4. The learning-round workflow uses five chunks within the first 80%, with three rounds:
   training through chunk `r`, gate on `r+1`, report on `r+2`. Report chunks differ, so the
   history is descriptive, not a controlled trend.
5. Strategy generalization uses split_v2 and policy A (fit 30%, calibrate 15%, evaluate 55%).
   That holdout is consumed and must not be used to redesign or retune a strategy.
6. Scores are anomaly scores, not calibrated probabilities/confidence.

## 6. Generalization evidence and limits

The saved split_v2 eligibility contract is labelled series with at least one window, not in the
frozen NAB-10 source, 5-minute interval, at least 2,000 rows, and no more than 5% off-grid
timestamps. Its holdout has already been evaluated once. The current supported evidence does
**not** show a learnable strategy outperforming the Z-score baseline. `adapt_zscore` is the
baseline; `adapt_iforest` is not supported on the held-out evidence.

Predictions currently accept only the strategy contract above and score the final 55% of one
series. The 20-alerts/day UI warning is untuned. Off-grid rows are dropped, not snapped.
Alert rules combine sample-count persistence with minute-based cooldown/severity, so non-5-minute
data can behave differently in generic Explore/Learning paths.

Feedback learning is a fresh run on the admitted series, not incremental model updating. Model
registry versions and strategy recipes are separate stores; publishing a newly learned model as
a prediction-ready strategy still requires a deliberate, evidence-backed workflow. Legacy
learning versions without artifact hashes remain historical and cannot be promoted/rolled back.

## 7. Tests and developer commands

From `Module1-Anomaly-Detection/` in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
streamlit run src/dashboard/app.py
```

The test suite includes preprocessing/features, detector behavior, label semantics, event
metrics, experiment guards, strategy/generalization, prediction storage/service/evaluation,
feedback/lineage, dashboard views, and `tests/test_e2e_lifecycle.py`.

The current verified snapshot passed **282 tests** and Ruff on 2026-11-13. These are code
validation results, not proof of broad real-world model performance. Avoid running one-time
final/holdout experiments to “verify” docs.

## 8. Handoff conventions

- Read this blueprint, `PROGRESS.md`, `ISSUES.md`, then the relevant implementation/tests.
- Keep saved final tests and consumed holdouts immutable.
- Do not infer metrics, test status, or browser validation from old diary entries; use dated
  evidence and run the narrowest relevant check.
- Update `GUIDE.md` for user-facing behavior, `PROGRESS.md` for verified work, and
  `ISSUES.md` for real open issues/limitations.
- No root `README.md` is present in the application folder at this snapshot; do not point
  contributors there as an existing source of truth.
