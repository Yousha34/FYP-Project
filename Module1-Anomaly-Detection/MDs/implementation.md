# Implementation and Maintenance Manual

This is the current implementation handoff, not an unstarted design proposal. It was checked
against the source and tests on 2026-11-13. For user instructions see [`GUIDE.md`](./GUIDE.md);
for the module map see [`Project Blueprint.md`](./Project%20Blueprint.md); for open risks see
[`ISSUES.md`](./ISSUES.md).

## 1. Verified status

| Workstream | Status | Current evidence / caveat |
|---|---|---|
| Offline data, preprocessing, features, detectors and event evaluation | Complete | Source modules and tests under `src/` and `tests/`. |
| Dashboard Data/Explore/Compare/Final/Learning/Registry | Complete | Streamlit pages under `src/dashboard/views/`. |
| One-time Final experiment guard | Complete | `src/experiments/runs.py`; legacy `nab10_v1` is read-only. |
| Generalization split and selection/holdout experiment | Complete | `split_v2` holdout is consumed; do not rerun or retune against it. |
| Immutable strategy recipes and compatibility checks | Complete | `src/predictions/strategy.py`; only an adaptation policy is accepted. |
| Prediction store and label-blind prediction service | Complete | `src/predictions/store.py`, `service.py`; predictions score only the final 55%. |
| Delayed evaluation and dashboard display | Complete | Reads saved outputs; labels are attached only after prediction. |
| Feedback decision and new-learning-run service | Implemented/tested | Not surfaced in Predictions UI; new learning version is not automatically a strategy. |
| Artifact lineage, promotion and rollback | Complete for new hashed versions | Legacy versions without hashes are historical/non-promotable. |
| End-to-end lifecycle | Complete in automated tests | Does not establish broad real-world model performance. |
| Latest validation | Passed 2026-11-13 | `python -m pytest -q`: 282 passed; `python -m ruff check .`: clean. |

The reported full-suite results are from this review's local run. Do not copy older `<N>` values
or browser-check placeholders in the historical progress diary as current test results.

## 2. Source of truth and repository layout

The Git root is `FYP-Project`; the application directory is `Module1-Anomaly-Detection/`.
Run Python commands from the application directory. Current project documentation is the six
Markdown files in this `MDs/` folder. There is no root `README.md` in the application folder at
this snapshot.

Source boundaries:

- `src/datasets/`, `src/loaders/`: NAB/upload discovery, CSV loading, label interpretation.
- `src/preprocessing/`, `src/features/`, `src/timeutil.py`: grid cleanup, chronological splits,
  feature generation, interval handling.
- `src/models/`, `src/scoring/`, `src/evaluation/`: detectors, threshold/alerts, event metrics.
- `src/pipeline.py`: label-aware one-series offline evaluation used by Explore/experiments.
- `src/experiments/`: config tuning/freezing/final-test guards and generalization experiment.
- `src/learning/`: historical rounds, per-series model artifacts, registry/lineage.
- `src/predictions/`: strategy recipes, label-blind prediction, persistent records, delayed
  evaluation, feedback checks and learning handoff.
- `src/dashboard/`: Streamlit router, shared helpers, plots, and seven UI pages.
- `tests/`: unit, regression, dashboard logic, storage, and lifecycle tests.

Runtime data/artifacts are not source: `data/raw/NAB/`, `data/uploads/`, and `experiments/`.
Preserve one-time markers and saved results.

## 3. Core execution contracts

### Offline evaluation (`src/pipeline.py::run_one`)

1. Load and regularize the series, then read optional labels.
2. Build past-only features and split chronologically 60/20/20.
3. Fit the selected detector on training features; if labelled, remove rows inside anomaly
   windows from training.
4. Calibrate threshold on normal validation rows (unlabelled thresholding uses all validation
   rows).
5. Score validation by default; `eval_on="test"` requires `final=True`.
6. Exclude boundary-crossing windows and alerts inside those excluded windows from evaluation.
7. Labelled runs get event metrics; unlabelled runs get detector-output summaries only.

The Final workflow adds experiment-level controls: tune on validation, freeze/hash the config,
verify the hash, run the test at most once, then read saved results. Do not use `run_one` as the
prediction service; it reads labels.

### Predictions (`src/predictions/`)

- Strategy JSON is immutable by ID/version and carries detector/parameters, feature config,
  threshold percentile, alert policy, data layout, execution policy, evidence/status, and recipe
  hash. Recipe hash covers prediction decisions and feature columns, not evidence/status/parent.
- Current strategy compatibility is 5-minute sampling, at least 2,000 raw rows, and at most 5%
  off-grid timestamps. Only policy `adapt` is accepted.
- `predict_series` reads timestamp/value data only, checks compatibility before creating a
  record, then writes a `created` record before model computation. It fits on the first 30%,
  calibrates on the next 15%, and scores/alerts on the final 55%.
- Successful prediction stores scores and alerts with hashes before marking the record complete.
  A compute error becomes an explicit failed record. Incompatible input creates no prediction.
- `evaluate_from_nab` is the point at which NAB labels may be read. Evaluation uses hash-verified
  saved alerts, stores label fingerprint and separate metrics/detail tables, and never reruns
  inference. Identical label fingerprints are idempotent; changed labels produce a new
  evaluation.
- Feedback requires a completed, labelled evaluation, matching dataset and exact strategy
  recipe/version, a learnable detector, an unprotected series, declared `refit_normal_rows`
  mode, and no prior accepted decision for that evaluation. Rejected decisions are recorded.
- `apply_feedback` rechecks the label hash, starts a new `run_learning` run with provenance,
  then links that run to the feedback record. It does not update the strategy registry.

### Learning and model registry

`run_learning` supports `iforest`, `lof`, and `ocsvm` (not stateless `zscore`). It uses only the
first 80% of each selected series, divides it into five chunks, trains three candidates on
chunks C1..Cr, gates from round 2 on C(r+1), and reports on C(r+2). The labelled gate uses pooled
event F1 and a false-alarms/day tolerance; the unlabelled gate is explicitly `UNVERIFIED`.

New model versions have joblib artifact hashes, parent/training/gate/promotion metadata. Promotion
requires passing evidence on a validation chunk outside training chunks; rollback changes only
the active pointer and appends to `active_log.jsonl`. Do not describe this as supervised detector
training from labels.

## 4. Generalization evidence and limits

`src/experiments/generalization.py` builds/validates the hash-checked split. `gen_policies.py`
evaluates policy A on a 30% fit / 15% calibration / 55% evaluation layout. Eligibility used
labelled series with >=1 window, 5-minute interval, >=2,000 rows, <=5% off-grid timestamps, and
excluded the frozen NAB-10 source.

The split_v2 holdout has been evaluated once; its `HOLDOUT_DONE` marker is intentional. Evidence
does not establish any learnable strategy as better than the Z-score baseline. Current bundled
`adapt_zscore` is a baseline; `adapt_iforest` is not supported on that holdout. A future strategy
change needs a new, untouched holdout and predeclared selection rules.

Other limits:

- `regularize` drops off-grid rows instead of snapping them; high off-grid share causes strategy
  rejection but still affects other workflows.
- Persistence uses sample counts (`k/n`), while cooldown/severity use minutes; non-5-minute
  behavior needs care.
- The prediction output is only the final 55% of one series; it is per-series adaptation, not
  zero-shot transfer.
- The alert-storm hint at 20 alerts/day is not a calibrated operational threshold.
- Event counts are small and benchmark-specific; do not treat UI performance as production
  evidence.
- Storage uses local JSON/CSV/joblib files, not a transactional multi-user database.
- No live collection, scheduling, external alert delivery, hosted inference, or authentication.

See `ISSUES.md` for the maintained open issues and limitations.

## 5. Safe change checklist

Before editing:

1. Read the relevant source and tests; do not rely on old plans as current contracts.
2. Check `git status` and leave unrelated/user-owned changes untouched.
3. Preserve final-test, consumed-holdout, label-blind prediction, labelled/unlabelled, and
   immutable-history boundaries.
4. Add focused tests for behavior changes; do not modify saved benchmark/holdout results to make
   tests or docs pass.

After editing:

1. Run the smallest relevant test selection, then full `python -m pytest -q` when behavior spans
   workflows.
2. Run `python -m ruff check .` from `Module1-Anomaly-Detection/`.
3. Record only results actually observed. Update `GUIDE.md` for user behavior, this manual and
   `Project Blueprint.md` for architecture/contract changes, `PROGRESS.md` for verified work, and
   `ISSUES.md` for actual open defects or resolution notes.
4. Inspect the final diff and confirm no generated datasets/experiments or unrelated files changed.

## 6. Current next work (not yet implemented)

1. Add clear feedback accept/reject/apply controls to the Predictions page, including eligibility
   results, duplicate/failed states, and provenance.
2. Define a separate review/promotion workflow for converting a feedback learning version into
   an immutable prediction strategy; require independent evidence before publication.
3. Collect a new untouched holdout before changing strategy based on model-performance evidence.
4. Separately design/test optional timestamp snapping and interval-aware alert semantics.

Do not treat these follow-ups as reasons to reopen or rerun completed final/holdout experiments.
