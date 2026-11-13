# Project Vision and Current-State Roadmap

**Reviewed against source, tests, and saved experiment artifacts: 2026-11-13.** This document
distinguishes shipped behavior from the target vision. The code and tests are authoritative;
test counts and experiment results are dated evidence, not guarantees of generalization.
For module/file details see [`Project Blueprint.md`](./Project%20Blueprint.md), and for user
instructions see [`GUIDE.md`](./GUIDE.md).

## 1. Product vision

Build an auditable, offline anomaly-detection workflow that can:

1. Prepare labelled or unlabelled time series without hiding data-quality problems.
2. Compare candidate detectors using explicit chronological or group-level data roles.
3. Freeze and version the exact strategy used for each saved prediction.
4. Generate predictions without reading ground-truth labels.
5. Attach labels later and evaluate the saved detections without rerunning the detector.
6. Admit eligible evaluated data into a new learning run only through an explicit recorded
   decision, with provenance, model lineage, and reversible promotion.

The project detects anomalies in observed values; it does not forecast future values. Detector
scores are not probabilities unless separately calibrated. Current scope is local/offline, not
continuous server monitoring or alert delivery.

## 2. Current implementation

| Area | Shipped behavior | Status / caveat |
|---|---|---|
| Data ingestion | NAB discovery/loading and CSV upload with optional labels. | Implemented for the current CSV/NAB contracts; not general-purpose ingestion. |
| Preprocessing/features | Regular time grid, short-gap interpolation, long-gap marking, chronological splits, past-only features. | Off-grid rows are dropped; intervals with too few samples omit rolling features. |
| Offline detector pipeline | Z-score, Isolation Forest, LOF, and One-Class SVM; thresholding, alerting, event metrics. | Explore and Compare use validation. Metrics are noisy when windows are few. |
| Final experiments | Validation tuning, frozen config SHA256, guarded one-time test and saved results. | Local file guard; `nab10_v1` is historical/read-only. |
| Historical learning | Three champion/challenger rounds over five chunks of the first 80%; versioned per-series models. | Retraining/model selection, not supervised learning from labels; differing report chunks are not a controlled trend. |
| Generalization study | Seeded category-stratified split_v2; policy A adapts per series using first 30% for fitting, next 15% for threshold, last 55% for evaluation. | Holdout consumed once; must remain protected. |
| Strategy recipes | Immutable recipe JSON/hash, evidence/status, and per-series compatibility checks. | Current compatibility is 5-minute, >=2,000 rows, <=5% off-grid. |
| Predictions | Label-blind service persists input/strategy hashes, scores, alerts, and details before labels. | Covers only the last 55%; per-series adaptation, not a transferable prefit model. |
| Delayed evaluation | Reads saved alert outputs; label hash, evaluation manifest, per-window table, and false-alarm table are stored separately. | Corrected labels create another evaluation; prediction artifacts remain unchanged. |
| Feedback and lineage | Eligibility checks, recorded accept/reject, label-hash recheck, new learning run with provenance, artifact hashes, promotion/rollback log. | Service/test route exists, but dashboard controls are missing. Learning registry does not automatically publish a prediction strategy. |
| Dashboard | Data, Explore, Compare, Predictions, Final, Learning, Registry. | Local Streamlit UI; feedback action is not currently surfaced. |

Latest code validation for this review: **282 tests passed** and `python -m ruff check .`
reported clean on 2026-11-13. These checks do not establish that a detector is accurate on new
domains.

## 3. Evidence and honest interpretation

The `split_v2` strategy study excluded the frozen NAB-10 source series and selected eligible
labelled series using fixed data-quality rules. Selection was repeated during development, then
the holdout was evaluated once. The stored conclusion is:

- The Z-score recipe is the baseline; it is not a learnable detector in the feedback workflow.
- The tested Isolation Forest adaptation did not meet the predeclared support rule on holdout.
- No learnable strategy has been shown to outperform the baseline on the evaluated held-out
  subsets. Do not describe the system as proven to improve from feedback.
- The holdout is consumed. Do not use it to tune thresholds, change layouts, or redesign a
  candidate and then cite it as independent evidence.
- The number of anomaly windows is small; one event can materially change recall/F1. Window-based
  precision can also be affected by repeated alerts inside one event.

Use the saved result files and `ISSUES.md` for exact current evidence and limitations. Do not
copy historical estimates or hand-entered experiment numbers without checking their artifact.

## 4. Important behavior and trust boundaries

### Offline evaluation path

`src/pipeline.py::run_one` reads labels, regularizes data, builds features, fits on chronological
training rows (excluding known anomaly-window rows when labelled), calibrates the threshold on
normal validation rows, then evaluates validation or a guarded test. A test run is permitted
only with `final=True`; Final experiments freeze a config and can run the test once.

### Prediction path

`src/predictions/service.py::predict_series` is separate from `run_one` and does not resolve or
read labels. A strategy recipe declares detector, parameters, threshold percentile, alert policy,
feature config, and layout. The selected series is adapted: 30% fit, 15% threshold calibration,
55% evaluation/prediction. Scores and alerts are committed before post-hoc label access.

The store keeps prediction, evaluation, and feedback records separate. It verifies saved scores
and alerts by SHA256. Label absence is distinct from a labelled empty window set; unlabelled
evaluation cannot carry accuracy metrics. Repeated evaluation with the same labels returns the
existing record; changed labels result in another evaluation.

### Learning and feedback path

Historical learning is unsupervised detector retraining. Labels are used to mask known anomaly
rows from training and to measure gates/reports, not as detector training targets. Feedback
admission requires a completed labelled evaluation, matching dataset/strategy, an unprotected
series, a learnable detector, and the declared `refit_normal_rows` mode. Accepted feedback starts
a new run; it does not mutate prior predictions, evaluations, or strategy recipes.

Promotion requires recorded passing evidence from a chunk outside that version's training
chunks. Rollback updates the active pointer and appends history; it does not delete old artifacts.
Legacy versions without artifact hashes are historical and cannot be promoted/rolled back.

## 5. Remaining gaps and risks

1. **User workflow:** Add dashboard UI for feedback eligibility, explicit accept/reject, apply,
   result lineage, and errors. The service route is implemented, but currently not user-facing.
2. **Strategy publication:** Define a safe, evidence-backed process to convert an accepted
   feedback learning version into a compatible immutable Predictions strategy. They are separate
   registries today.
3. **Generalization:** Build a new untouched holdout before changing strategy based on evaluation
   evidence. `split_v2` must remain a consumed holdout.
4. **Sampling robustness:** `regularize` drops off-grid points. Optional snapping needs a
   predeclared tolerance, tests, data-quality reporting, and new independent evidence.
5. **Alert interval semantics:** persistence is measured in samples while cooldown/severity use
   elapsed minutes. Test/design behavior for non-5-minute series before claiming interval
   consistency.
6. **Persistence:** JSON/CSV/joblib files are local and file-based, not transactional or suitable
   for concurrent multi-user updates.
7. **Evaluation limits:** very small event counts, dataset-specific thresholds, and changing
   series regimes constrain claims; 20 alerts/day is an untuned UI warning only.
8. **Operational scope:** streaming, scheduling, server integrations, authentication, deployment,
   monitoring, and alert delivery have not been implemented.

## 6. Roadmap

### User-facing lifecycle completion

- Add a Predictions-page feedback panel that shows all eligibility checks and records explicit
  decisions; rejected decisions should also remain inspectable.
- Allow an accepted decision to start exactly one new learning run, show its provenance, and
  report whether the run produced a promotable champion.
- Keep “learning model version” and “prediction strategy version” distinct until a deliberate
  strategy-publication contract and held-out evidence exist.
- Add tests for UI state, duplicate actions, service/storage failure, and immutable history.

### Better evidence and robustness

- Preserve split_v2; define new source/selection/holdout groups before looking at new model
  results. Report per-category coverage and pooled counts.
- Only after independent data exists, consider off-grid snapping and interval-aware alert policies.
- Record a new dated test/lint result after changes; never overwrite existing one-time experiment
  outputs to refresh documentation.

## 7. Completion criteria for the broader vision

The broader vision is not complete merely because the lifecycle APIs and synthetic tests pass.
At minimum:

- A user can perform the full labelled and unlabelled prediction/evaluation/feedback lifecycle
  from the UI with labels unavailable during prediction.
- Every prediction pins strategy and input hashes; later evaluation uses saved outputs only.
- An accepted update has explicit provenance, separate validation evidence, and a resulting
  strategy only if that strategy satisfies a predeclared publication policy.
- New strategy claims rely on an untouched held-out dataset/series, not the consumed split_v2.
- Old predictions, evaluations, versions, and final-test artifacts remain unchanged.
- Any production/live-monitoring claim is deferred until that scope is designed and tested.

## 8. Documentation ownership

- `GUIDE.md`: user operations, setup, dashboard semantics, and limitations in Roman Urdu.
- `Project Blueprint.md`: current architecture, module boundaries, artifacts, and commands.
- `PROGRESS.md`: dated implementation diary and latest verified status.
- `ISSUES.md`: open defects/limitations and verified fixes.
- `implementation.md`: implementation contracts, current task status, and safe handoff checklist.
