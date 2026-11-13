# Implementation Manual

This is the code-level execution guide for evolving the existing offline anomaly-detection project into the Learning + Predictions system described in [`PROJECT_VISION_BLUEPRINT.md`](./PROJECT_VISION_BLUEPRINT.md). It is a roadmap, not a claim that the proposed components already exist.

## 0. Status and source-of-truth rules

- **Current manual status:** newly created; all implementation tasks below are **NOT STARTED**.
- **This documentation task does not implement application code.**
- Existing code and tests are authoritative for current behavior. Re-read a target file before editing it; this manual is detailed guidance, not a substitute for code inspection.
- Keep current final-test guards, chronological split rules, label honesty, and regression results unless a task explicitly changes them with tests and justification.
- Never use final-test or prediction-only data for tuning. Do not expose/read ground-truth labels in the prediction-generation path.
- No score is a probability or confidence unless a model explicitly calibrates it as such. In this project's current detectors, describe outputs as anomaly scores/ranks.
- The project currently detects anomalies in observed time-series data; it does not forecast future values or future anomaly windows. Do not label detection results “forecast” without implementing a separate forecasting capability.

### Documentation files: actual names and responsibilities

At the time this manual was created, the `MDs/` folder contains:

| Actual file | Responsibility |
|---|---|
| [`ISSUES.md`](./ISSUES.md) | Open bugs and their resolution history. |
| [`PROGRESS.md`](./PROGRESS.md) | Completed work, decisions, limitations, and handoff status. |
| [`Project Blueprint.md`](./Project%20Blueprint.md) | Current repository/module overview. |
| [`PROJECT_VISION_BLUEPRINT.md`](./PROJECT_VISION_BLUEPRINT.md) | Target system, gap analysis, and high-level roadmap. |
| `implementation.md` (this file) | Code-level task order and execution contracts. |

Other documents refer to `PLAN_DASHBOARD_V2.md`, `MODULE1_BUILD.md`, `GUIDE.md`, and `README.md`; verify their actual presence before relying on them. `PLAN_DASHBOARD_V2.md` was not present in the `MDs/` listing inspected for this manual. Do not invent its contents or silently rename existing documents.

## A. Implementation overview

### Objective

Extend the existing Python/Streamlit offline benchmark into an auditable workflow that:

1. Learns and selects a strategy using historical data with explicit train/selection/test roles.
2. Versions the strategy, configuration, threshold policy, feature contract, and evidence used to approve it.
3. Applies that pinned strategy to unseen data without reading labels.
4. Persists predictions/detections before labels can be evaluated.
5. Attaches ground truth later as a separate record and computes event metrics only when labels exist.
6. Admits evaluated data into future learning only through an explicit, recorded policy.

### Target runtime architecture

```text
Dataset files + metadata
        |
        +--> existing loaders / validation / regularization
                    |
                    +--> Learning service
                    |      train candidates -> validation/gate -> select
                    |      -> versioned strategy/artifacts -> learning history
                    |
                    +--> Predictions service (MUST NOT read labels)
                           pin strategy -> score -> threshold -> alerts
                           -> persist immutable prediction artifact
                                      |
                         labels attached later, if available
                                      |
                           Evaluation service -> separate evaluation record
                                      |
                           explicit feedback decision
                                      |
                           new learning run/version with lineage
```

### Reuse, modify, and add

- **Reuse:** `load_series`, `regularize`, `build_features`, detector interfaces, alert construction, event evaluation, dataset upload/registry, experiment guards, and learning-round logic.
- **Modify:** learning/registry metadata so a selected strategy is complete and reproducible; dataset identity/role metadata; dashboard navigation and summary surfaces; tests and handoff docs after implementation tasks.
- **Add:** explicit strategy contract, prediction record/store/service, delayed evaluation and feedback decision records, and a Predictions dashboard view.
- **Do not replace:** the existing Final experiment workflow. Final testing and Predictions are distinct: a final test evaluates a frozen experiment once; Predictions operate on new inputs and create a persistent lifecycle.

### Critical architecture decision: how a learned strategy runs on a new series

Current `run_learning` fits one detector **per series**. It does not create one globally transferable fitted model. `load_champion(run_dir, key)` also requires a series key already stored in that run. Therefore an unseen series cannot safely use the current champion artifact just by changing the key.

Before enabling prediction, Phase 1 must test and approve an explicit execution policy:

1. **Transfer policy:** one model artifact trained on historical source series can score a held-out series; validate with leave-series/dataset-out experiments.
2. **Calibration/adaptation policy:** apply the learned model family, parameters, feature contract, threshold policy, and alert policy, but fit/calibrate on an explicitly designated *unlabelled calibration prefix* of the new series; score only later rows. This is not a zero-shot prediction of the calibration prefix.

The strategy metadata must identify which policy was validated. A prediction request must fail clearly if the strategy has no applicable policy or the data do not meet its contract. Do not silently fall back from transfer to per-series fitting.

## B. Current architecture versus target

### Current verified module boundaries

| Current path | Current responsibility / contract |
|---|---|
| `src/pipeline.py` | `run_one(key, model, params=None, root=NAB_ROOT, eval_on="val", final=False, pct=99.0, k=3, n=5, cool=DEFAULT_COOLDOWN)`: load/regularize, read labels, build features, fit on training rows, calibrate threshold on validation, alert and evaluate. Test requires `final=True`. It reads label windows, so it is **not** the future prediction entry point. |
| `src/loaders/nab_loader.py` | `load_series(csv_path)` returns a UTC-indexed `value` DataFrame; `series_key`, `load_windows`, `add_point_labels`. |
| `src/datasets/labels.py` | Resolves optional ground truth and preserves distinction between unlabelled and labelled with zero windows. |
| `src/datasets/registry.py`, `upload.py` | Lists NAB/uploads; validates and stores CSVs in NAB-like local layout. |
| `src/preprocessing/clean.py`, `split.py` | Grid regularization, gap metadata, chronological split, anomaly-row masking, and boundary-window rules. |
| `src/features/build.py` | Past-only feature construction; output rows with missing features are dropped and index alignment is required. |
| `src/models/base.py`, detector modules | `BaseDetector.fit/score`; higher score means more abnormal. `ScaledDetector` fits its scaler on training rows and enforces feature columns for DataFrames. |
| `src/scoring/threshold.py`, `alerts.py` | Percentile threshold calibration and persistence/cooldown/severity alert generation. |
| `src/evaluation/events.py`, `summary.py` | Event metrics, pooling, window tables, false alarm classification, and labelled/unlabelled summaries. |
| `src/experiments/runs.py` | File-based experiment lifecycle: create, validation tuning, config freeze/hash, one-time final test, result artifacts. |
| `src/learning/rounds.py` | `run_learning(...)` progressively trains per-series candidates on the first 80%, gates challengers, reports rounds, and writes artifacts. |
| `src/learning/registry.py` | Saves/loads per-series joblib models, version metadata, and active champion reference. |
| `src/dashboard/app.py`, `src/dashboard/views/` | Streamlit Data, Explore, Compare, Final, Learning, Registry pages. No Predictions page exists yet. |
| `tests/` | pytest coverage for pipeline, data, splits, metrics, experiment locks, learning, and dashboard. Add new tests here in the established style. |

### Target folder/file layout

`[EXISTING]` means inspect and extend the current file. `[NEW]` means proposed; it does not currently exist.

```text
src/
  predictions/                         [NEW package]
    __init__.py                        [NEW]
    types.py                           [NEW prediction/evaluation records]
    strategy.py                        [NEW strategy contract and compatibility]
    store.py                           [NEW file-backed prediction repository]
    service.py                         [NEW prediction orchestration, no labels]
    evaluation.py                      [NEW delayed evaluation orchestration]
    feedback.py                        [NEW feedback eligibility/decision policy]
  learning/
    rounds.py                          [EXISTING; enrich selected-strategy metadata]
    registry.py                        [EXISTING; strategy metadata/artifact validation]
    view.py                            [EXISTING; optional strategy/history views]
  datasets/
    registry.py                        [EXISTING; stable dataset/series identity]
    upload.py                          [EXISTING; preserve input and label provenance]
  dashboard/
    app.py                             [EXISTING; register Predictions page]
    views/
      predictions.py                   [NEW]
  evaluation/events.py                 [EXISTING; reuse as evaluation primitive]
tests/
  test_predictions.py                  [NEW prediction/store/service tests]
  test_prediction_evaluation.py        [NEW delayed evaluation tests]
  test_feedback.py                     [NEW policy/lineage tests]
  test_strategy.py                     [NEW strategy compatibility tests]
  test_dashboard_predictions.py        [NEW UI logic tests]
experiments/
  predictions/<prediction_id>/         [NEW runtime artifact convention; generated, not source]
  learning/<run_id>/                   [EXISTING runtime learning records]
```

No new dependency is required for the initial local/offline implementation. Use current JSON/CSV/joblib conventions and standard-library atomic file replacement. Revisit SQLite only if concurrent writers, querying, or transactional guarantees become a real requirement.

## C. Sequential implementation phases and task board

All task statuses begin at **NOT STARTED**. An AI must update them only after implementation and verification.

| Phase / Task | Status | Objective and dependencies |
|---|---|---|
| P0-T1 Baseline and contracts | NOT STARTED | Confirm current tests/lint and freeze lifecycle invariants. First task; no feature depends on assumed test output. |
| P1-T1 Held-out generalization experiment | NOT STARTED | Determine what “use learned strategy on unseen series” can mean empirically. Depends on P0-T1. |
| P1-T2 Enforce strategy applicability | NOT STARTED | Add explicit transfer/adaptation policy and compatibility validation. Depends on P1-T1. |
| P2-T1 Versioned strategy record | NOT STARTED | Persist complete reusable strategy metadata from learning, not only model files. Depends on P1-T2. |
| P3-T1 Prediction domain records and store | NOT STARTED | Add separate immutable prediction/evaluation/feedback records using local file persistence. Depends on P2-T1. |
| P3-T2 Label-blind prediction service | NOT STARTED | Generate and persist scores/alerts without loading labels. Depends on P3-T1. |
| P3-T3 Predictions dashboard | NOT STARTED | Expose input selection, strategy selection, prediction, and history without revealing labels first. Depends on P3-T2. |
| P4-T1 Delayed ground-truth evaluation | NOT STARTED | Attach labels only after an artifact exists and evaluate that artifact. Depends on P3-T2. |
| P4-T2 Evaluation display/history | NOT STARTED | Show label status, metrics, windows, false alarms, and provenance. Depends on P4-T1. |
| P5-T1 Feedback eligibility and decision | NOT STARTED | Record whether evaluated data may enter a new learning run; no silent updates. Depends on P4-T1. |
| P5-T2 Version lineage and rollback | NOT STARTED | Link resulting versions to parent, labels, evaluation, and decision. Depends on P5-T1 and P2-T1. |
| P6-T1 End-to-end and docs acceptance | NOT STARTED | Verify complete labelled/unlabelled lifecycles and update operational docs after code work. Depends on all previous tasks. |

### Phase 0 — Baseline and lifecycle contracts

**Objective:** Preserve current behavior and agree on machine-enforced distinctions among training, validation, final test, and prediction data.

**Existing code:** `src/pipeline.py`, `src/experiments/runs.py`, `src/learning/rounds.py`, `src/learning/registry.py`, `src/datasets/labels.py`, current tests.

**New files:** None for P0-T1.

**Code-level changes:** No runtime changes unless baseline tests uncover a task-blocking failure. Record current `run_one` behavior and existing file artifact conventions in task notes. Write down invariants before implementing them:

- Final test is guarded and run once for each experiment.
- Prediction creation never invokes label resolution, label masks, or evaluation.
- Label absence means “not validated,” not “zero anomalies.”
- A labelled key with an empty label list means labelled with zero events.
- Fitted model, feature schema, threshold, alert policy, input fingerprint, and strategy version are pinned for a prediction.
- No feedback data enters training until after a distinct evaluation and explicit approval.

**Dependencies:** None.

**Integration:** This is the compatibility baseline for all later phases.

**Testing:** Run `pytest -q` and `ruff check .` (or repository-local venv commands if needed). Capture actual result only; do not copy old counts as current. Confirm `tests/test_final_guard.py`, `test_runs.py`, `test_pipeline.py`, `test_learning.py`, and `test_unlabelled.py` are included.

**Completion criteria:** Baseline commands pass or every pre-existing failure is documented and isolated; all invariants are expressed as testable requirements.

### Phase 1 — Prove unseen-series generalization policy

#### P1-T1 Held-out generalization experiment

**Objective:** Test whether either transfer or calibration/adaptation can reuse learned strategy on data not used for model selection.

**Existing code:** `src/preprocessing/split.py`, `src/experiments/runs.py`, `src/learning/rounds.py`, `src/pipeline.py`, detector modules, `src/evaluation/events.py`.

**New files:** Prefer a focused `src/experiments/generalization.py` only if existing run modules cannot express grouped folds cleanly; otherwise extend the existing experiment helper. Add `tests/test_generalization.py`.

**Code-level changes:**

1. Define groups by series/dataset identity. Keep every row of a held-out series out of fitting, parameter selection, and threshold selection.
2. Compare:
   - a transferable fitted model (train on source series, score held-out series), if the detector/features permit it; and
   - an adaptation protocol with a predeclared unlabeled calibration/training prefix, threshold calibrated only on that prefix, and detections reported only on later rows.
3. Include per-series metrics and pooled counts. Do not average F1 ratios; reuse `pool_events`.
4. Keep model/configuration selection nested within training groups. The held-out group is evaluation only.
5. Record whether each candidate is `transfer`, `per_series_adaptation`, or unsupported. Do not blend their results.
6. Do not expose labels to candidate fitting or thresholding; use held-out labels only in the final evaluation step of this experiment.

**Proposed interface (not existing):**

```python
def evaluate_generalization(
    root: str | Path, dataset_id: str, series_keys: list[str], *,
    model: str, params: dict, pct: float, policy: str,
) -> dict: ...
```

**Dependencies:** P0-T1.

**Integration:** The resulting evidence determines the allowed `execution_policy` for a strategy. Do not build a UI that offers an unvalidated policy.

**Testing:** Synthetic grouped-fold test asserts held-out series IDs never enter train/tune/calibration; perturb held-out labels and assert fitted artifacts/configs are identical; perturb held-out values and assert no fit/tune contamination; verify result records include per-series support and pooled counts. Add a real NAB held-out-series run as an explicit manual experiment, not an ordinary nondeterministic unit test.

**Completion criteria:** At least one policy has reproducible held-out evidence and an explicit coverage/limitations report; otherwise prediction deployment remains blocked for that strategy.

#### P1-T2 Enforce strategy applicability

**Objective:** Make “can this strategy run on this series?” a validation decision, not an assumption.

**Existing code:** `src/features/build.py`, `src/models/base.py`, `src/learning/registry.py`.

**New files:** `src/predictions/strategy.py`, `tests/test_strategy.py`.

**Code-level changes:** Define a typed strategy descriptor with strategy ID/version, detector family, params, feature config/schema and ordered columns, threshold method/value, alert settings, training data identities, validation evidence, execution policy, supported sampling/data contract, and optional artifact reference. Implement `validate_strategy_for_series(strategy, metadata) -> list[str]`; return explicit incompatibilities (schema, interval, model scope, policy, or missing artifact). Validate fitted model feature columns before score. Never silently reorder incompatible inputs unless that behavior is already specified by the feature builder.

**Dependencies:** P1-T1.

**Integration:** Learning/registry creates descriptors; prediction service must validate one before reading/scoring input; UI displays only compatible versions.

**Testing:** Valid strategy loads; missing keys/schema mismatch/unsupported policy fail with actionable errors; training series IDs and strategy policy are preserved.

**Completion criteria:** Unsupported strategy/data pairs are rejected before generating or persisting predictions.

### Phase 2 — Persist a reproducible strategy from learning

#### P2-T1 Versioned strategy record

**Objective:** A selected champion must carry enough information to reproduce and apply the exact validated strategy, not just a detector object.

**Existing code:** `src/learning/rounds.py`, `src/learning/registry.py`, `src/learning/view.py`; existing run artifact layout `experiments/learning/<run_id>/`.

**New files:** Use P1's `src/predictions/strategy.py`; no new storage technology.

**Code-level changes:**

- Extend saved version metadata with feature configuration/schema hash, detector/params, model scope, execution policy, training dataset/series fingerprints and time ranges, selection/gate/report evidence, threshold policy and the concrete threshold needed by the declared execution policy, alert policy, parent version (if any), code/dependency identity where available, and creation time.
- Save a portable strategy descriptor alongside each version (`strategy.json` proposed); model artifacts remain joblib files using existing registry conventions.
- Persist a threshold produced strictly by the declared calibration data. Do not reconstruct a threshold from labels at prediction time.
- Validate metadata/artifact existence in registry load functions and raise clear errors for corrupt/incomplete versions.
- Add `load_strategy(run_dir, version, key_or_scope)`; do not change `load_champion` semantics silently. A prediction must pin a concrete version at creation, not resolve active champion on every page render.
- Keep rejected challengers as history if they were trained, but only expose an accepted version as deployable when its metadata says so.

**Proposed interface (not existing):**

```python
def load_strategy(run_dir: str | Path, version: int, scope: str | None = None) -> Strategy: ...
def validate_strategy(strategy: Strategy) -> None: ...
```

**Dependencies:** P1-T2.

**Integration:** Extend the current run/version artifacts; maintain backward reading of legacy `meta.json` where reasonable. Legacy versions lacking strategy metadata must be displayed as historical and non-deployable, not misinterpreted.

**Testing:** Round-trip descriptor/model loading; exact threshold, feature order, alert policy, and version ID survive save/load; missing/corrupt artifact fails; old runs still list in Registry but cannot be selected as prediction-ready without explicit compatibility evidence.

**Completion criteria:** One accepted learning version is reproducibly loadable and marked deployable only for its validated policy/scope.

### Phase 3 — Prediction records, label-blind service, and UI

#### P3-T1 Prediction domain records and local store

**Objective:** Introduce separate persistent records before writing the inference path.

**New files:** `src/predictions/__init__.py`, `src/predictions/types.py`, `src/predictions/store.py`; `tests/test_predictions.py`.

**Proposed records:**

```python
@dataclass(frozen=True)
class PredictionRecord:
    prediction_id: str
    dataset_id: str
    series_key: str
    input_sha256: str
    strategy_id: str
    strategy_version: str
    execution_policy: str
    created_at: str
    status: str                 # created | completed | failed
    prediction_artifact: str

@dataclass(frozen=True)
class EvaluationRecord:
    evaluation_id: str
    prediction_id: str
    label_source: str
    labels_sha256: str
    evaluated_at: str
    metrics: dict

@dataclass(frozen=True)
class FeedbackRecord:
    feedback_id: str
    evaluation_id: str
    decision: str               # pending | accepted | rejected
    reason: str
    resulting_run_id: str | None
    resulting_version: str | None
```

These are proposed contracts; refine only when implementation proves a field cannot be computed or persisted. Do not combine prediction output, ground truth, and evaluation metrics into one mutable document.

**Storage convention (proposed):**

```text
experiments/predictions/<prediction_id>/
  prediction.json        # input/strategy identity and lifecycle status
  scores.csv             # timestamp, score, threshold, above-threshold flag
  alerts.csv             # output of build_alerts
  evaluations/<evaluation_id>.json
  labels/<label_version>.json   # only if labels are uploaded into this workflow
```

If labels are already stored in the dataset registry, store their immutable reference and fingerprint rather than copying them. Use atomic temp-file + replace for each record, unique IDs, validate paths under the configured store root, and report I/O/JSON errors explicitly. Never silently return an empty history on corrupt records.

**Dependencies:** P2-T1.

**Integration:** File-backed repository follows current experiment/learning patterns. It is not a database; preserve the interface so a database implementation can replace it later without changing services/UI.

**Testing:** Round-trip each record; ensure a prediction record can exist without evaluation/labels; duplicate IDs fail; atomic-write failure does not expose a success state; corrupt JSON raises an explicit repository error; paths cannot escape store root.

**Completion criteria:** Prediction, evaluation, and feedback records are independently stored and linked by IDs; old artifacts are never overwritten.

#### P3-T2 Label-blind prediction service

**Objective:** Generate scores and anomaly candidates using a pinned strategy and persist them before any ground-truth access.

**Existing code to reuse:** `load_series`, `regularize`, `build_features`, `BaseDetector.score`, detector joblib artifacts, `build_alerts`, `infer_step`/feature config utilities.

**Existing code not to call:** `run_one`, `labels_for_series`, `normal_mask`, `windows_in_part`, any dashboard banner that loads/shows label counts. `run_one` reads labels and performs evaluation; it is not a prediction-only boundary.

**New file:** `src/predictions/service.py`; expand `tests/test_predictions.py`.

**Proposed interface:**

```python
def create_prediction(
    root: str | Path,
    dataset_id: str,
    key: str,
    strategy: Strategy,
    *,
    store: PredictionStore,
) -> PredictionRecord: ...
```

**Code-level flow:**

1. Resolve the series path and compute a stable hash of the exact source bytes (or canonical normalized input plus source hash; document which is used).
2. Load values only with `load_series`; regularize and validate interval/schema. Do not load labels JSON or label columns.
3. Validate strategy compatibility. If its policy requires a calibration prefix, split chronologically according to the predeclared ratio/length in the strategy; fit/calibrate only that prefix and produce predictions only for later rows. If policy is transfer, load its pinned fitted artifact. No unrecorded fallback.
4. Build the expected feature columns; score only supported rows and align score index to the regularized timestamps. NaN/warm-up/gap rows cannot alert.
5. Apply the strategy's pinned threshold and `build_alerts` settings. If threshold is calibrated from a prefix, record exact prefix boundaries, mask policy, and threshold in the immutable prediction metadata.
6. Persist prediction manifest and score/alert outputs. Only return success after all required artifacts are durably written; failures are explicit and leave a failed/incomplete record with no success-shaped fallback.
7. Store anomaly score as a score, not a probability. Actual anomaly truth is not part of this output.

**Dependencies:** P3-T1 and P2-T1.

**Integration:** Service uses existing pure pipeline primitives but has a separate label-free orchestration path. All UI actions call this service, not detector code directly.

**Testing:** Monkeypatch label-loading functions to raise and prove prediction succeeds without calling them; prove changed labels do not change output or artifact; prove same input + same deterministic strategy reproduces output; verify persisted artifact appears before evaluation; verify gaps are not flagged and feature timestamps align; unsupported/incompatible strategy fails.

**Completion criteria:** One prediction can be created, persisted, and reopened without ground truth having been read.

#### P3-T3 Predictions dashboard

**Objective:** Expose safe prediction generation and history without leaking labels before the prediction is committed.

**Existing files:** `src/dashboard/app.py`, `src/dashboard/common.py`, `src/dashboard/plots.py`, `src/dashboard/views/data.py`.

**New files:** `src/dashboard/views/predictions.py`, `tests/test_dashboard_predictions.py`.

**Code-level changes:**

- Register the page in `app.py`.
- Let the user select a dataset/series and a compatible, version-pinned strategy.
- Do not show actual windows/label summaries before prediction persistence. The prediction workflow must use label-free input presentation; avoid `common.load_data`, which currently returns labels along with the regularized series.
- Call `create_prediction`, show model/strategy version, input hash, execution policy, number of scored points/alerts, and a clear “not validated” state.
- Display scores/alerts and an immutable prediction ID. History selection reads saved prediction artifacts, not recalculates.
- Errors from parsing, compatibility, model scoring, and persistence must be visible and actionable.

**Dependencies:** P3-T2.

**Integration:** Data page remains for exploration; Predictions becomes a separate page. Do not put this into Final or weaken final-test guards.

**Testing:** Streamlit page tests with labelled and unlabelled datasets; before prediction, no labels/windows visible; after success, artifact ID shown; rerendering history does not rerun inference; service/persistence errors displayed.

**Completion criteria:** User can select a compatible strategy, generate one prediction, review it later, and see an honest unvalidated status.

### Phase 4 — Delayed ground-truth evaluation

#### P4-T1 Evaluate a stored prediction

**Objective:** Attach labels after prediction creation and evaluate the exact saved alerts, not a fresh run.

**Existing code:** `src/datasets/labels.py`, `src/evaluation/events.py`, `src/evaluation/summary.py`.

**New files:** `src/predictions/evaluation.py`, `tests/test_prediction_evaluation.py`.

**Proposed interface:**

```python
def evaluate_prediction(
    prediction_id: str,
    labels: list[Window],
    *,
    label_source: str,
    store: PredictionStore,
) -> EvaluationRecord: ...
```

**Code-level changes:**

- Load the persisted prediction/alerts and ground truth only in this post-prediction operation.
- Validate label format/timezone/range; retain label provenance and a hash. Preserve the difference between `label_source="none"` and a labelled empty list.
- Apply the same inclusive window semantics and period boundaries as `evaluate_events`.
- For labelled records, save counts, precision/recall/F1 where defined, false alarms/day, delay, per-window table, and false alarm list (or references/CSVs).
- For no labels, do not create accuracy metrics; status remains unvalidated and show only detector-output counts/rates.
- Create a new evaluation record. Never alter `scores.csv`, `alerts.csv`, or prediction metadata to contain actual labels or evaluation results.
- Make evaluation idempotency explicit: same prediction + same label fingerprint should return the existing evaluation or reject duplicate creation with a clear message; changed labels create a new label/evaluation version.

**Dependencies:** P3-T2 and P3-T1.

**Integration:** Reuse `evaluate_events`, `window_table`, `false_alarm_list`; do not call `run_one` or refit a detector.

**Testing:** Correct TP/FP/FN/window match, boundary semantics, delay, undefined metrics, empty labelled windows, absent labels, timezone normalization, label hash versioning, and prediction file hashes unchanged after evaluation.

**Completion criteria:** Ground truth can be attached later and evaluated against the persisted prediction without rerunning the model.

#### P4-T2 Evaluation display and history

**Objective:** Show a truthful, provenance-aware comparison.

**Existing files:** `src/dashboard/views/predictions.py`, `src/dashboard/plots.py`, `src/learning/view.py` as presentation-pattern references.

**Code-level changes:** Add a label/evaluation action after a prediction exists; render counts, metrics, per-window caught/missed status, false alarms, label source/hash, prediction strategy/version, and evaluation ID. For unavailable labels, render “not validated”; never render zero precision/recall/F1 as if measured.

**Dependencies:** P4-T1.

**Testing:** UI tests for labelled, labelled-empty, unlabelled, and failed evaluation states; ensure a new evaluation does not mutate prior history.

**Completion criteria:** The user can distinguish candidate detections from ground truth and locate exact provenance of every metric.

### Phase 5 — Controlled feedback learning

#### P5-T1 Feedback eligibility and decision policy

**Objective:** Make the decision to learn from new data explicit, auditable, and downstream of evaluation.

**Existing code:** `src/learning/rounds.py`, `src/learning/registry.py`, `src/experiments/runs.py`.

**New file:** `src/predictions/feedback.py`; `tests/test_feedback.py`.

**Code-level changes:**

- Define `assess_feedback(evaluation, dataset_meta, current_strategy) -> FeedbackDecision`.
- Unlabelled or unevaluated predictions cannot be accepted as labelled feedback. An explicitly experimental unsupervised adaptation path, if later added, must be separately named and cannot claim ground-truth improvement.
- Require verified labels, evaluation completion, non-overlap with protected final-test sets, and a declared update mode before admission.
- Record accepted/rejected decision, actor/source, reason, evaluation/label fingerprint, target model/strategy, and timestamp.
- On acceptance, create a **new learning run** referencing the feedback decision. Never mutate the original strategy or its records.
- Require validation on data separate from the newly admitted training data before promoting a new version.

**Dependencies:** P4-T1 and P2-T1.

**Integration:** Feedback service is the only route from a prediction evaluation into learning. It calls a new `run_learning`-compatible workflow or a narrowly extended learning service; do not embed retraining in evaluation.

**Testing:** Cannot admit without labels/evaluation; rejected decision is persisted; final-test/prediction overlap is rejected; accepted data is linked to a new run; original prediction/evaluation hashes stay unchanged; candidate fails promotion when gate criteria regress.

**Completion criteria:** Every training update has an explicit, queryable decision and lineage; no automatic hidden retraining occurs.

#### P5-T2 Model lineage and rollback

**Objective:** Preserve old champions and make promotion reversible.

**Existing files:** `src/learning/registry.py`, `src/learning/rounds.py`, `src/learning/view.py`.

**Code-level changes:** Extend version metadata with parent strategy version, feedback ID, evaluation ID, training dataset/label fingerprints, training/validation roles, promotion criteria/results, reason, and artifact hashes. Keep previous versions immutable. Add a rollback operation that changes only the active reference after validating the target artifact; it must not delete versions or rewrite past predictions.

**Proposed interface:**

```python
def promote_version(run_dir: str | Path, version: int, evidence: dict) -> None: ...
def rollback_active(run_dir: str | Path, version: int, reason: str) -> None: ...
```

**Dependencies:** P5-T1.

**Integration:** Registry page shows parent/child versions, feedback source, decision, and active/rolled-back state. Predictions continue pointing at the exact version used at creation.

**Testing:** Parent chain integrity; failed promotion leaves active version unchanged; rollback preserves historical active/prediction metadata; missing/corrupt target artifact blocks rollback/promotion.

**Completion criteria:** Version updates and reversions do not alter any previous experiment, prediction, or evaluation.

### Phase 6 — End-to-end acceptance

#### P6-T1 Complete lifecycle verification

**Objective:** Demonstrate the vision across learning, unseen prediction, optional labels, and controlled update.

**Existing/new files:** All modules above, `tests/`, `MDs/PROGRESS.md`, `MDs/ISSUES.md`, `MDs/Project Blueprint.md`, and `MDs/implementation.md` during actual future implementation.

**Required end-to-end sequence:**

1. Train/select using historical training and validation groups only.
2. Freeze and persist a strategy with an explicit validated unseen-data execution policy.
3. Predict on a held-out dataset/series with labels inaccessible to the service.
4. Verify prediction artifact and strategy/input hashes exist before labels are attached.
5. Attach ground truth separately and compute event metrics from persisted detections.
6. Decide feedback eligibility; reject unlabelled or protected data.
7. If accepted, create a new run/version with lineage and evaluate promotion on a separate validation set.
8. Reopen original prediction/evaluation and prove they are unchanged.

**Dependencies:** P0 through P5 complete.

**Testing:** Unit + integration + dashboard checks; small synthetic deterministic datasets in CI; NAB or custom held-out experiment as an explicit documented evaluation. Run full `pytest -q` and `ruff check .` before claiming the overall feature is complete.

**Completion criteria:** All acceptance criteria in Section J pass and each new limitation is written plainly in user-facing docs.

## D. File-by-file implementation instructions

### Existing files to modify

#### `src/learning/rounds.py` — existing

- **Current role:** historical chunking, per-series fitting, gate decisions, report metrics, and `experiments/learning/<run_id>/` artifacts.
- **Modify:** retain `prepare_series`, `fit_version`, `score_chunk`, `eval_on_chunk`, `gate_decision`, and `run_learning` semantics. Add a strategy-finalization step that saves only the metadata/threshold policy actually needed for inference and is based on approved calibration data.
- **Do not:** claim labels train an unsupervised detector. Labels currently exclude known anomaly rows and support gate/evaluation; detector fitting remains unsupervised.
- **Inputs/outputs:** existing `run_learning(root, keys, model, params, pct, alerts=None, dataset_id="nab", base=LEARN_BASE, progress=None) -> dict`; extend returned/saved metadata without breaking current keys.
- **Calls/called by:** Learning dashboard calls it; it calls loader, preprocessing, features, detector, scoring, evaluation, and registry.
- **Errors:** preserve `ValueError` for unsupported models, empty/duplicate keys, insufficient rows; surface artifact-write/training failures rather than fabricating a run.
- **Tests:** keep `tests/test_learning.py`; add assertions for complete strategy descriptor, explicit calibration policy, no test-data leakage, no prediction-only data before feedback approval, and unchanged old run readability.

#### `src/learning/registry.py` — existing

- **Current role:** `save_version`, `list_versions`, `read_meta`, `write_active`, `read_active`, `load_model`, `load_champion`; joblib model artifact per series plus `meta.json`.
- **Modify:** add strategy descriptor persistence/loading, artifact and schema validation, immutable version evidence, and explicit deployable/not-deployable status.
- **Inputs/outputs:** preserve current methods; proposed `save_strategy(...)` and `load_strategy(...)` should use concrete version IDs.
- **Calls/called by:** learning rounds write; Predictions service reads; Registry view displays.
- **Errors:** missing file, invalid metadata, version mismatch, and joblib load failures must propagate as clear domain/file errors.
- **Tests:** extend `tests/test_learning.py` or add `tests/test_strategy.py` for backward-compatible listing and strict prediction readiness.

#### `src/experiments/runs.py` — existing

- **Current role:** file-backed experiment IDs, tuning/freeze/hash, one final test, saved results.
- **Modify only if required:** add common dataset fingerprint or grouped evaluation metadata, but do not merge prediction IDs into `exp_id` or weaken `get_state`, `verify_frozen`, or `run_final`.
- **Calls/called by:** Final/Registry pages and learning ID helpers. New Predictions service should use a separate prediction store.
- **Tests:** `tests/test_runs.py`; existing one-time and changed-config guards must stay passing.

#### `src/datasets/registry.py` and `src/datasets/upload.py` — existing

- **Current role:** NAB/upload discovery; validate and save timestamp/value data with optional labels in an NAB-like layout.
- **Modify:** add stable source/input fingerprint and label provenance only where it can be computed without changing existing key semantics. Ensure prediction page can refer to values independently of labels.
- **Do not:** change the meaning of absent labels vs an empty labelled-window list.
- **Tests:** `tests/test_datasets.py`, `tests/test_labels.py`, and new input-fingerprint tests.

#### `src/pipeline.py` — existing

- **Current role:** `run_one` evaluates a series and deliberately reads labels; `test` is guarded by `final=True`.
- **Modify:** avoid turning it into the prediction service. At most extract a genuinely label-free shared scoring helper if duplication is material and tests prove both paths preserve semantics.
- **New prediction path:** `src/predictions/service.py` must be the orchestration boundary.
- **Tests:** `tests/test_pipeline.py`, `tests/test_unlabelled.py`, and no-label-access tests for prediction.

#### `src/evaluation/events.py` — existing

- **Current role:** event metrics and utilities such as `evaluate_events`, `pool_events`, `alert_summary`, `window_table`, `classify_alerts`, `false_alarm_list`.
- **Modify:** only for a clearly missing reusable metric/report helper. Keep inclusive window boundaries and the unlabelled no-accuracy contract.
- **Calls/called by:** pipeline, comparison, and delayed prediction evaluation.
- **Tests:** `tests/test_events.py`, `tests/test_window_table.py`, `tests/test_unlabelled.py`.

#### `src/dashboard/app.py` — existing

- **Current role:** Streamlit navigation to Data, Explore, Compare, Final, Learning, Registry.
- **Modify:** register `views/predictions.py` using existing `st.Page` pattern. Do not access labels at router level.
- **Tests:** extend dashboard navigation/view tests.

#### `src/dashboard/common.py` and `src/dashboard/views/` — existing

- **Current role:** shared data selection/rendering and existing page presentation. `load_data` returns labels, so it is not safe for pre-prediction display/service input.
- **Modify:** add label-blind input helper only if the service/UI needs it; Prediction view must call prediction service and separately call post-prediction evaluation actions.
- **Tests:** existing `tests/test_dashboard_views.py`; add `tests/test_dashboard_predictions.py`.

### New files to create, in dependency order

#### `src/predictions/__init__.py` — new

Package marker and intentionally small public exports. Avoid import-time loading of datasets/models or Streamlit.

#### `src/predictions/types.py` — new

Owns typed `Strategy`, `PredictionRecord`, `EvaluationRecord`, `FeedbackRecord`, and validation/status enums or `Literal` aliases. Keep JSON serialization explicit; timestamps use UTC ISO format, NaN metrics become JSON `null` using existing `jsonable` conventions where suitable. No detector execution or UI code here.

#### `src/predictions/strategy.py` — new

Owns strategy schema versioning, validation, applicability checks, feature/interval compatibility, and loading a pinned model artifact through learning registry helpers. It must not read dataset labels. Return clear compatibility errors; do not silently substitute model settings.

#### `src/predictions/store.py` — new

Owns create/read/list/update-status operations for prediction records, separate evaluation/feedback records, score/alert artifact paths, ID validation, atomic JSON writes, and safe root containment. Use CSV for tabular outputs to match this repository. No Streamlit, model fitting, or ground-truth metric logic.

Suggested API:

```python
class PredictionStore:
    def create_prediction(self, record: PredictionRecord, scores: pd.DataFrame,
                          alerts: pd.DataFrame) -> None: ...
    def read_prediction(self, prediction_id: str) -> tuple[PredictionRecord,
                                                           pd.DataFrame, pd.DataFrame]: ...
    def list_predictions(self) -> list[PredictionRecord]: ...
    def save_evaluation(self, record: EvaluationRecord, details: dict) -> None: ...
    def list_evaluations(self, prediction_id: str) -> list[EvaluationRecord]: ...
    def save_feedback(self, record: FeedbackRecord) -> None: ...
```

#### `src/predictions/service.py` — new

Owns prediction orchestration: source identity/hash, label-blind load, regularize, compatibility validation, declared fit/adaptation policy, features, scores, threshold, alerts, and persistence. Inputs are dataset/root/key and pinned strategy; output is a `PredictionRecord`. It must not import `src.datasets.labels` or call `run_one`.

#### `src/predictions/evaluation.py` — new

Owns delayed evaluation. Reads persisted alerts and a supplied/resolved label version only after prediction exists; calls `evaluate_events`, `window_table`, `false_alarm_list`; stores a separate immutable evaluation. It must not fit/re-score models.

#### `src/predictions/feedback.py` — new

Owns feedback eligibility and decision persistence; requires an evaluation, verified label provenance, permitted dataset roles, and explicit acceptance. It may start a new learning workflow only after decision creation. No implicit training in this module.

#### `src/dashboard/views/predictions.py` — new

Owns Streamlit interaction only. Select compatible strategy/data, create prediction, display persisted artifacts, reveal/attach labels only in the later evaluation action, and show feedback decisions. It should not implement model or metric logic inline.

#### New test files — new

- `tests/test_strategy.py`: schema compatibility and deployability.
- `tests/test_predictions.py`: store/service contracts and label blindness.
- `tests/test_prediction_evaluation.py`: evaluation uses persisted outputs and immutable records.
- `tests/test_feedback.py`: controlled update gates and lineage.
- `tests/test_dashboard_predictions.py`: page states and no premature label display.

## E. Detailed Learning workflow

### Current behavior to preserve and extend

1. The dashboard chooses one or more series from `src/datasets/registry.py` and supplies their root/keys to `run_learning`.
2. `prepare_series` loads and regularizes each series, reads label windows, takes the first 80%, cuts it into five time chunks, and builds past-only features.
3. `fit_version` fits a new detector for each series on chunks available to the round; labelled anomaly rows are removed from fitting.
4. The gate uses labelled event metrics when available. For unlabelled series it uses alert/flagged-rate constraints and records `UNVERIFIED`.
5. A candidate is promoted/rejected according to `gate_decision`; versions and round history are written under `experiments/learning/`.
6. The code records a champion per learning run and per-series model artifacts. It does not create a globally transferable champion automatically.

### Target code-level workflow

1. **Ingest and identify:** validate every series and store dataset ID, series key, interval, source fingerprint, label state/provenance, and group/domain.
2. **Assign roles:** mark series/groups as train, validation/selection, final test, or prediction-only. Group holdout takes precedence over row-wise temporal splitting for generalization claims.
3. **Prepare:** reuse `regularize`, `time_split`, `build_features`, and anomaly-row removal. Store counts of dropped/interpolated/gap rows and exact time boundaries.
4. **Train candidates:** instantiate only existing detectors from `DETECTORS`; fit scalers/models on training-only features. The detector is unsupervised: labels can mask known anomaly rows and evaluate results, not act as detector targets unless a future supervised model explicitly implements that.
5. **Tune/select:** evaluate params/threshold policy using validation groups only. For multiple series, pool event counts via `pool_events`, and preserve per-series metrics and coverage. Predeclare tie-breaks and minimum label support.
6. **Threshold:** calibrate only on a designated calibration set with no use of evaluation labels. Persist exact numeric threshold or a declared calibration recipe and the exact data range/fingerprint. A prediction cannot choose a threshold using its own labels.
7. **Alerting:** persist `k`, `n`, cooldown, and any alert settings with the strategy. Reuse `build_alerts`; NaN scores never alert.
8. **Evaluate:** report TP/event-detected, FN/missed windows, false alarms, precision, recall, F1, false alarms/day, and delay only where labels and denominator permit. Keep no-label summaries separate.
9. **Select/promote:** apply a fixed policy to gate groups; store the candidate decision, reason, metrics, version, and active pointer. Unlabelled gate results are explicitly unverified.
10. **Save history:** retain configs, split and group manifests, data/label hashes, detector artifacts, feature schema, threshold, alert policy, versions, and metrics.
11. **Demonstrate future applicability:** use Phase 1 held-out evidence to mark strategy execution policy and supported scope. Do not interpret “best on one series” as best on every new series.

### What “improvement” means here

There are three different operations and the code/docs must name them correctly:

- **Model/configuration selection:** choose a stronger candidate from fixed detector families/configurations based on held-out validation. Existing tuning and champion/challenger mostly do this.
- **Retraining/adaptation:** fit the chosen detector family again on more permitted historical or approved new data. Existing rounds do this on the first 80% of historical series.
- **Algorithmic learning:** update detector parameters from labels in a defined supervised/online learning objective. Existing unsupervised detectors do not do this.

The target system initially promises controlled retraining and selection from accumulated, evaluated experience—not that an unsupervised detector “learns from labels.” Any claim of learning from labels requires a separately specified objective, data use, loss/training method, and tests.

## F. Detailed Predictions workflow

### Required sequence

1. **Choose new input:** select/upload a time series and resolve source fingerprint and schema. Do not make its labels visible.
2. **Choose version:** select one accepted strategy version, not an unpinned “latest champion” alias. Show its applicability policy and evidence.
3. **Validate compatibility:** check timestamps, value column, interval, feature schema, strategy scope, and overlap against protected training/test IDs.
4. **Predict label-blind:** call `create_prediction`; it reads values, regularizes, applies the declared transfer or calibration-prefix policy, computes anomaly scores, threshold flags, and alerts. It must never resolve labels.
5. **Persist first:** atomically persist prediction ID, input hash, strategy ID/version/hash, policy, calibration/training boundaries, thresholds, scores, and alerts. Only after successful persistence may the UI enable label attachment.
6. **Separate detection from truth:** saved scores/alerts are the system's anomaly candidates. Actual anomaly windows are a later external ground-truth input, not a second model output.
7. **Evaluate later:** call `evaluate_prediction` on the saved alert artifact and a selected label version. Persist evaluation separately; do not run the detector again.
8. **Display honestly:** for labelled data show event counts and valid metrics with per-window status; for absent labels show alerts/scores and “accuracy not validated.”
9. **Feedback:** require a separate explicit decision; if approved, create a new learning run/version with lineage. Keep original prediction and evaluation unchanged.

### Data flow/API contracts

```text
Predictions view
  -> create_prediction(root, dataset_id, key, pinned_strategy, store)
       -> label-blind source loader
       -> strategy compatibility check
       -> preprocessing/features
       -> pinned fitted model OR declared prefix adaptation
       -> threshold + build_alerts
       -> PredictionStore.create_prediction(...)
  <- PredictionRecord + saved artifact references

Later:
Predictions view
  -> evaluate_prediction(prediction_id, label_source/version, store)
       -> load persisted prediction alerts
       -> resolve/validate actual labels
       -> evaluate_events + window_table + false_alarm_list
       -> PredictionStore.save_evaluation(...)
  <- EvaluationRecord
```

If labels are absent, do not create a fake empty ground-truth set. If labels are present but contain zero windows, the evaluation is labelled and recall/F1 may be undefined; show that case explicitly.

## G. Persistence design

### Existing persistence (reuse)

- Experiments: `experiments/runs/<exp_id>/experiment.json`, proposed/chosen config YAML, tuning CSVs, `FINAL_TEST_DONE`, and result directories.
- Learning: `experiments/learning/<run_id>/config.json`, `history.csv`, `rounds.json`, `registry/vN/meta.json`, per-series `.joblib`, and `active.txt`.
- Dataset uploads: `data/uploads/<name>/data/...`, `labels/combined_windows.json`, and `meta.json`.

These are local files, not a relational database. Start by adding explicit repository interfaces and atomic writes for the new prediction lifecycle; do not migrate existing artifacts as a prerequisite.

### Proposed relationships

```text
Dataset/Series 1 --- * Experiment
Experiment 1 --- * StrategyVersion
StrategyVersion 1 --- * Prediction
Prediction 1 --- * Evaluation
Evaluation 1 --- 0..1 FeedbackDecision
FeedbackDecision 0..1 --- 1 LearningRun / resulting StrategyVersion
```

### Required persisted fields

| Record | Minimum fields |
|---|---|
| Dataset/Series identity | dataset ID/kind, series key, source path or upload ID, input/content hash, timestamp range, row count, sampling interval, schema, label state/source/hash, creation/import time. |
| Experiment/learning run | run ID, source dataset/series IDs and hashes, role/split/group manifests, model family/config, feature schema/hash, threshold/alert policy, code/dependency identity where practical, metrics, decisions, timestamps. |
| Strategy version | stable strategy ID/version, artifact refs/hash, detector/params, ordered feature schema/config, threshold/policy, execution scope, parent version, validation/gate evidence, training data fingerprints/roles, promotion status/reason. |
| Prediction | prediction ID, input hash/series, pinned strategy ID/version/artifact hash, policy, calibration range if any, threshold, timestamp, status, score/alert refs/hashes. No actual labels. |
| Evaluation | evaluation ID, prediction ID, label source/version/hash, evaluated time, counts/metrics, per-window/false-alarm artifact refs. |
| Feedback decision | feedback ID, evaluation ID, accept/reject, reason/actor/time, permitted data roles, resulting learning run and version if accepted. |

### File transaction and reproducibility rules

- Write a temporary file in the same directory, flush/close, then replace the target; write a completed status only after all required prediction artifacts are present.
- Use unique IDs and never overwrite an existing prediction/evaluation/version. A corrected label set creates a new label/evaluation version.
- Hash the exact input representation used and the model/strategy/config artifacts. Record the hash algorithm and canonicalization rule.
- Avoid persisting secrets or absolute machine-specific paths as the only source identity. Store relocatable dataset IDs plus relative artifact paths where feasible.
- JSON must encode non-finite metric values as `null`; preserve counts so pooled metrics can be recomputed.
- A future database migration should implement the same repository interface and preserve IDs/hashes; it is not required for the first working offline version.

## H. Service and dashboard integration

### Services

| Service | Responsibility | Contract |
|---|---|---|
| Strategy registry (extend learning registry) | List/load immutable strategy versions and validate artifacts. | `load_strategy(run_id, version, scope) -> Strategy`; explicit error if not deployable. |
| Prediction service (new) | Label-blind score/alert and persist. | `create_prediction(root, dataset_id, key, strategy, store) -> PredictionRecord`. |
| Prediction store (new) | Persist/read/list independent prediction/evaluation/feedback records. | `create/read/list` operations; errors surfaced, no silent empty-on-corruption. |
| Evaluation service (new) | Evaluate stored detections against supplied/resolved labels. | `evaluate_prediction(prediction_id, labels, label_source, store) -> EvaluationRecord`. |
| Feedback service (new) | Decide if evaluation/data can enter a new learning run and record why. | `assess_feedback(evaluation, dataset_meta, strategy) -> FeedbackDecision`; accepted flow starts a new versioned run. |

These are in-process Python services. Do not add a web API framework: the existing app is a local Streamlit dashboard and the vision does not require network APIs.

### Dashboard behavior

- `app.py` registers a new Predictions page.
- `views/predictions.py` calls services, not model/evaluation implementation details directly.
- Prediction mode hides labels until prediction persistence confirms completion.
- An evaluation action is a separate user action and creates an evaluation ID.
- A feedback action is a third explicit action with eligibility and decision reason.
- Registry/history views link by immutable IDs and show the strategy used at prediction time, not just the current active model.

## I. Testing strategy

### By phase

| Phase | Must-prove outcomes |
|---|---|
| P0 | Current baseline tests/lint result captured; protected final/test and labelled/unlabelled invariants identified. |
| P1 | Held-out series never leaks into fitting, parameter selection, or threshold calibration; results are per-series plus correctly pooled. |
| P2 | Strategy artifact round-trips with exact model/schema/threshold/alerts/policy; unsupported versions are blocked. |
| P3 store | Prediction/evaluation/feedback records are separate, immutable, linked, atomically written, and reopenable; corrupt writes/errors are explicit. |
| P3 service | Prediction runs with label resolver disabled; labels cannot alter prediction; output is reproducible and saved before evaluation. |
| P3 UI | No ground truth displayed before prediction; re-open does not recompute; failure is visible. |
| P4 | Evaluation uses stored alerts, respects inclusive event windows/timezones, calculates supported metrics, and never mutates predictions. |
| P5 | No feedback without an eligible evaluation; every update has a recorded decision and parent/child lineage; old results remain unchanged. |
| P6 | Full labelled and unlabelled end-to-end lifecycles; final-test guard still works; complete suite and lint pass. |

### Test commands and scope

- Fast focused runs while implementing: `pytest tests/test_strategy.py tests/test_predictions.py -q` (adjust for the task).
- Related regression tests: `pytest tests/test_pipeline.py tests/test_unlabelled.py tests/test_learning.py tests/test_runs.py -q`.
- Full acceptance: `pytest -q` and `ruff check .`.
- Use `tmp_path` synthetic datasets for unit/integration tests. Do not consume or rewrite the real one-time final-test markers/results in tests.
- For the crucial “prediction before labels” guarantee, monkeypatch `labels_for_series`, `resolve_labels`, or label-file access to raise during prediction; assert the service still succeeds and its output is identical when label files differ.
- For leakage tests, mutate one role at a time (held-out labels, held-out values, final-test rows, later chunks) and assert earlier fitting/config/prediction outputs remain invariant where expected.
- If an expected invariant does not hold, fix or document it before marking the task complete; do not weaken the test to hide leakage.

## J. Final acceptance criteria

The overall system is complete only when all criteria below are verified:

### Learning and evaluation

- Multiple time series are ingested and processed with stable dataset/series identity.
- Training, validation/model selection, final test, and prediction-only roles are explicit and enforced.
- Model and parameter comparisons use only training/validation data; final test remains one-time and isolated.
- Pooled metrics are computed from counts, with per-series metrics retained.
- Actual event count, detected events, missed events, false alarms, precision, recall, F1, false alarms/day, and delay are persisted when meaningful.
- Unlabelled inputs never receive ground-truth accuracy metrics.
- The system distinguishes configuration/model selection, retraining/adaptation, and supervised learning from labels.

### Strategies and predictions

- Every deployable strategy is versioned, reproducible, and carries its model/feature/threshold/alert contract and validation evidence.
- The chosen transfer or calibration/adaptation policy has held-out evidence and is enforced for each prediction.
- Predictions use a pinned strategy version and a new input identity; unsupported data/strategy pairs fail explicitly.
- Prediction generation does not read or reveal actual labels.
- Scores, thresholds, alerts, model/version IDs, input/label-independent hashes, and timestamps are persisted before labels can be evaluated.
- Prediction artifacts are never rewritten when evaluation, corrected labels, or future model versions arrive.
- Detector scores are not described as probability/confidence unless separately calibrated and validated.

### Evaluation, feedback, and reproducibility

- Later ground truth is stored/referenced separately and linked to the exact prediction.
- Evaluation uses saved prediction outputs and does not refit or silently rerun the model.
- No-label predictions remain “not validated”; labelled-empty data is distinct and metrics are shown as undefined where appropriate.
- Feedback is impossible before evaluation and requires an explicit recorded accept/reject decision.
- Accepted feedback creates a new run/version with parent, data/label hashes, policy, and promotion evidence; previous versions remain available for rollback.
- Original prediction/evaluation records remain readable and unchanged after feedback and rollback.
- Data leakage and lifecycle ordering have automated tests, and all relevant tests plus Ruff pass.

## Future AI execution rules

For each coding task:

1. Read the relevant four context docs and this task's source/tests before editing. The actual current docs use mixed capitalization; preserve filenames.
2. Start at the first **NOT STARTED** task whose dependencies are **COMPLETED**. Update its status to **IN PROGRESS** only when starting implementation.
3. Keep the task small. If a task is too large, split it into numbered subtasks and record dependencies before code changes.
4. Implement only the listed scope; do not silently change the target architecture or skip a task. Explain and document any necessary deviation.
5. Run focused tests, fix failures, then run `ruff check .` and relevant regression tests. Never mark completion based only on code presence.
6. After verified implementation, update `PROGRESS.md` with completed/ongoing work; update `ISSUES.md` only for actual issues/fixes; update `Project Blueprint.md` if actual architecture/files changed.
7. Keep `PROJECT_VISION_BLUEPRINT.md` unchanged unless the user explicitly changes the vision.
8. Update this file's task status only after implementation and tests are verified. Use only **NOT STARTED**, **IN PROGRESS**, **BLOCKED**, or **COMPLETED**. State blockers and evidence.
9. Do not claim test results that were not run. Do not run or reset an existing final test, prediction, or artifact to make a task appear complete.
10. Do not implement the whole roadmap in one massive change. Finish and hand off one task at a time.
