# Project Vision, Current-State Assessment, and Roadmap

This document records the intended end state of the anomaly-detection project, what the repository currently implements, the remaining gaps, and a practical development roadmap. It is intended as a handoff document: a future AI or contributor should be able to understand the product goal and continue work without asking the user to restate it.

> **Scope and honesty:** This is an assessment of the repository and documentation available when this file was written. It is not a claim that every workflow was manually exercised during this documentation task. Test counts and completed-work claims below are attributed to the project progress log. Re-check the code and run the relevant tests before relying on them after further changes.

## 1. Product vision

The project is intended to become an anomaly-detection system with two connected but distinct workflows:

1. **Learning:** learn from historical, labelled time series; measure performance; compare models/configurations; retain reproducible results; and promote improvements only under a controlled validation policy.
2. **Predictions:** apply a previously learned and versioned strategy to genuinely unseen data. Save predictions before exposing labels, then evaluate against labels if they become available. Only after evaluation may data be considered for future learning.

The product must distinguish training, validation, final test, and new prediction data. It must not claim validated accuracy when ground-truth labels are absent. It must preserve the predictions and model version used at prediction time, even if future learning produces a different model.

### Learning outcomes to track

- Actual anomaly/event count, true positives, false negatives, and false positives.
- Precision, recall, F1, false alarms per day, and detection delay where labels and data support them.
- Results per model, time series, dataset, configuration, and experiment version.
- Which model/configuration was selected, the data split used, and why a champion was or was not promoted.
- Reproducible inputs, parameters, software/dependency version, and result lineage.

### Prediction outcomes to preserve

- Input dataset/series identity and fingerprint, prediction time, strategy/model version, and configuration hash.
- Predicted anomaly candidates, time windows, scores, and confidence only where the detector supports a meaningful score.
- A prediction artifact created before ground truth is made available to the validation step.
- Subsequent actual labels, evaluation results, and any approved learning update as separate, linked records.
- An explicit “unlabelled / not validated” state when actual labels are unavailable.

## 2. Current completion estimate

These are approximate engineering estimates of the requested end-state functionality, not a count of pages or files. “Implemented” means a meaningful part of the desired workflow exists in the repository; it does not imply a production-grade, fully automated, continuously learning service.

| Area | Estimated completion | Evidence and remaining gap |
|---|---:|---|
| Overall vision | **40%** | A substantial offline dataset-to-evaluation workflow, dashboard, experiment locking, and historical learning-round workflow exist. The central new-data prediction lifecycle and post-prediction feedback path are not implemented as a distinct, persisted workflow. |
| Learning functionality | **55%** | `src/learning/rounds.py` implements progressive historical chunks and a champion/challenger gate; `src/learning/registry.py` stores versions and an active champion. This is bounded offline learning/model selection, not an ongoing feedback system that learns from evaluated unseen predictions. |
| Predictions functionality | **15%** | `src/pipeline.py` can run detection on a time series and the dashboard exposes offline exploration/final evaluation. There is no separate “predict first, reveal labels later” workflow or prediction artifact lifecycle. |
| Model training and improvement | **35%** | Detectors fit on training data and rounds retrain candidates on progressively larger historical chunks. Improvement is a rule-based selection/promotion of candidate models/configurations, not a general learning mechanism that changes detector capability from accumulated feedback. |
| Performance evaluation | **75%** | Event-level evaluation and labelled/unlabelled behavior are implemented in `src/evaluation/events.py` and `src/evaluation/summary.py`. Metrics are subject to limited labelled windows and offline benchmark limitations. Do not equate this with validated generalization. |
| Experiment and model persistence | **55%** | Experiment configs, final-run markers/results, and versioned learning artifacts are stored under `experiments/`. Current persistence is primarily local files and joblib/JSON/CSV, not a transactional, queryable prediction/feedback store with complete lineage and migration policy. |
| New-dataset generalization | **20%** | Dataset registry and CSV upload support broaden inputs, and the pipeline supports per-series processing. There is no dedicated unseen-dataset generalization evaluation or evidence that the historical champion is suitable for a new domain. |
| Prediction validation and feedback learning | **5%** | Labels can be evaluated during offline runs, but a prediction saved before labels, later validation, immutable original results, and controlled admission of newly evaluated data into learning are not present as a complete workflow. |

The overall estimate is deliberately lower than the apparent dashboard completeness: the key gap is the missing lifecycle that turns a frozen strategy into an auditable prediction on unseen data, then safely incorporates later ground truth.

## 3. What is implemented

The status below reflects the documented repository design and listed modules. “Implemented” means a corresponding working code path is described and tested in the existing project records; confirm current behavior against code and tests before extending it.

### 3.1 Data selection, loading, and preparation

| Feature | What it does and how | Vision fit | Status |
|---|---|---|---|
| NAB dataset loading | `src/loaders/nab_loader.py` reads NAB time series and anomaly-window metadata; handles timestamps, sorting, duplicate removal, and label windows. | Supplies historical labelled series for learning and evaluation. | Implemented for the supported NAB format. |
| Dataset/series registry | `src/datasets/registry.py` discovers available series and supports dataset selection; upload handling is in `src/datasets/upload.py`. | Supports multiple series and custom CSV sources. | Implemented for current supported formats; not a general data-ingestion platform. |
| Optional labels | `src/datasets/labels.py` handles label representation/conversion. The documented workflow distinguishes labelled from unlabelled series. | Avoids falsely reporting accuracy when labels do not exist. | Implemented for current label formats and workflows. |
| CSV uploads | `src/datasets/upload.py` validates and registers user uploads, with dataset/series selection exposed in the Data page. | Allows custom input data. | Implemented for current upload contract; broader schema support is not implied. |
| Regularization and cleaning | `src/preprocessing/clean.py` regularizes time grids, tracks gaps/interpolation, and handles off-grid rows. | Makes time series suitable for consistent feature extraction. | Implemented; large gaps and dropped rows remain data-quality considerations. |
| Temporal split | `src/preprocessing/split.py` creates chronological train/validation/test partitions and masks/removes known anomaly rows from training. | Establishes basic leakage discipline for offline evaluation. | Implemented; this is not yet a full dataset-level model-selection protocol for unseen domains. |

### 3.2 Features and detectors

| Feature | What it does and how | Vision fit | Status |
|---|---|---|---|
| Feature construction | `src/features/build.py` builds value, rolling, lag, difference, and time-derived features; documented windows adapt to sampling interval. | Creates detector inputs for time-series data. | Implemented, with time-based windows and coarse-step safeguards documented. |
| Z-score detector | `src/models/zscore.py` computes rolling, past-only scores. | Baseline anomaly detector. | Implemented; simple/stateless relative to the learned model registry. |
| Isolation Forest | `src/models/iforest.py` fits a scikit-learn detector and produces anomaly scores. | Candidate detector for comparison and learning rounds. | Implemented. |
| Local Outlier Factor | `src/models/lof.py` uses novelty detection for scoring new feature rows. | Candidate detector. | Implemented. |
| One-Class SVM | `src/models/ocsvm.py` provides another candidate detector, including train subsampling behavior. | Candidate detector. | Implemented. |
| Scaling and shared model interface | `src/models/base.py` centralizes detector behavior and scaling for applicable models. | Makes model comparison and pipeline integration consistent. | Implemented. |
| Alert generation and thresholding | `src/scoring/threshold.py` calibrates a threshold using validation data; `src/scoring/alerts.py` converts scores to alert events with persistence/cooldown behavior. | Turns scores into anomaly candidates. | Implemented for the offline pipeline; threshold policy is not yet a separately versioned prediction strategy. |

### 3.3 Pipeline, evaluation, and dashboard

| Feature | What it does and how | Vision fit | Status |
|---|---|---|---|
| Per-series pipeline | `src/pipeline.py` coordinates preparation, splitting, features, detector fit/scoring, thresholding, and evaluation. | Core execution path for offline detection. | Implemented for the current pipeline contract. |
| Event-based evaluation | `src/evaluation/events.py` compares alerts with labelled anomaly windows and computes event metrics, including precision/recall/F1, false alarms per day, and detection delay where defined. | Measures detection performance. | Implemented; metric validity depends on labels and sample size. |
| Labelled/unlabelled summaries | `src/evaluation/summary.py` and dashboard logic present appropriate summaries; unlabelled data is not supposed to receive label-based accuracy claims. | Supports honest reporting. | Implemented for documented workflows. |
| Dashboard pages | `src/dashboard/app.py` routes Data, Explore, Compare, Final, Learning, and Registry views under `src/dashboard/views/`. | Gives a user-facing path through selection, evaluation, learning, and stored results. | Implemented as an offline dashboard; a dedicated Predictions section is missing. |
| Explore and Compare | `src/dashboard/views/explore.py` and `compare.py` use validation data for interactive exploration and model comparison. | Supports model/configuration analysis without final-test tuning. | Implemented; exploration metrics are not a substitute for unseen-data validation. |
| Final experiment workflow | `src/experiments/runs.py`, `src/experiments/final_test.py`, and `src/dashboard/views/final.py` support tuning/freezing and a guarded, one-time final test for an experiment. | Protects a final test from repeated interactive tuning. | Implemented as a local-file guard; filesystem markers are not a security boundary or transactional database. |

### 3.4 Historical learning and persistence

| Feature | What it does and how | Vision fit | Status |
|---|---|---|---|
| Learning rounds | `src/learning/rounds.py` uses chronological chunks, trains candidate versions on earlier chunks, and compares them with the current champion on a gate chunk. The documented scheme uses only the first 80% of a series and leaves its final test portion untouched. | Accumulates historical experience and tests candidate promotion. | Implemented as offline progressive retraining/model selection. |
| Champion/challenger rule | A candidate is promoted only when its gate metrics satisfy the documented fixed criteria; unlabelled results are explicitly unverified. | Prevents promotion based only on a candidate existing or one metric improving. | Implemented, but the gate and threshold use limited data and do not prove broad generalization. |
| Model registry | `src/learning/registry.py` stores versioned model artifacts and metadata, and identifies the active champion. | Reuses the selected historical strategy. | Implemented locally for learning runs. |
| Experiment artifacts | `src/experiments/` and `experiments/` hold configs, markers, tuning outputs, test outputs, and learning-round artifacts. | Enables some result review and reproducibility. | Partially implemented; lineage and persistence are file-based and not a complete prediction history. |
| Tests and linting | `tests/` covers pipeline, data, detectors, metrics, experiment guards, learning, and dashboard behavior. `MDs/PROGRESS.md` records 153 tests passing and Ruff clean for the documented milestone. | Protects existing workflows and future changes. | Test coverage exists; the recorded results are historical and were not rerun for this document. |

## 4. What is missing or incomplete

### 4.1 First-class Predictions workflow

There is no distinct user-facing and persisted prediction workflow that:

1. Selects a previously validated, versioned strategy for an unseen dataset/series.
2. Runs without using or exposing ground-truth labels.
3. Persists immutable predictions, score outputs, candidate windows, model/config version, input identity, and timestamp.
4. Later accepts or reveals labels and links them to the original prediction artifact.
5. Evaluates those predictions without overwriting the original prediction or claiming validation when labels are absent.

This is the most important gap because the requested product is not only a benchmark dashboard.

### 4.2 Controlled feedback and future learning

The existing learning rounds use historical chunks and model/configuration gates. They do not yet define a lifecycle for admitting a newly evaluated prediction dataset into future training. Missing policy decisions include:

- Which label sources are trusted and how label corrections are represented.
- Whether a dataset may be reused for training after evaluation, and under what approval.
- How to prevent a prediction/test set from later becoming tuning data without explicit versioned lineage.
- How to retain the original model and evaluation result when a later champion changes.
- Whether updates are per-series, per-domain, or global; and how regressions trigger rollback.

### 4.3 Generalization evidence

Selecting a winner on one set of historical series is not evidence that it will perform best on a new series or dataset. The project needs grouped or leave-series/dataset-out validation, domain-aware reporting, and a policy for “no suitable model” outcomes. A new series may have a different interval, scale, seasonality, noise distribution, or anomaly definition.

### 4.4 Persistence and reproducibility boundaries

Current results and model versions are persisted locally as files. The system does not yet provide a single durable, queryable record of:

- dataset and series fingerprints;
- split membership and label versions;
- prediction-before-label timestamps;
- exact model artifact, parameters, threshold, feature schema, and software version;
- post-hoc labels and evaluation;
- feedback admission, retraining decision, parent/child model lineage, and rollback.

Local marker files can prevent accidental repeated runs within the expected workflow, but they are not an immutable or multi-user transactional control.

### 4.5 Experimental limitations

- NAB provides a limited number of labelled anomaly windows in the documented selected set; small counts make pooled and per-series metrics noisy.
- Historical round reports use different chunks, so trends are not a controlled, same-test proof of improvement.
- Learning rounds are not proof that the strategy generalizes to a new dataset.
- Threshold calibration, score comparability, and feature compatibility across different sampling intervals/domains need explicit contracts.
- The project is documented as offline. Scheduling, streaming, alert delivery, model serving, and operational monitoring are outside current scope.
- The documented final-test guard and data split discipline must remain intact while adding prediction workflows.

## 5. Architecture assessment

### Strengths to preserve

- The project has a modular Python structure: dataset/loading, preprocessing, features, models, scoring, evaluation, learning, experiments, and dashboard concerns are separated.
- The time-series pipeline has explicit chronological splits and known-anomaly removal from training where labels are available.
- The evaluation layer uses anomaly events/windows rather than relying only on point accuracy.
- Labelled and unlabelled paths are distinguished, preventing unsupported accuracy claims.
- Experiment freezing and one-time final-test markers express a valuable reproducibility and leakage-control policy.
- Learning rounds use historical chunks and an explicit champion/challenger rule rather than silently replacing a model.
- Existing tests cover many core behaviors; extend those patterns instead of replacing working components.

### Limitations to address

- The current architecture is strongest as an offline benchmark/experiment system. It has no explicit `Prediction` domain entity or service.
- Prediction creation and evaluation are not separate stages with separate permissions/data visibility.
- The model registry has champion artifacts, but a prediction needs to pin an immutable artifact/configuration version, not resolve “current champion” later.
- File-based results are simple and appropriate for a local prototype, but weak for concurrent use, atomic updates, querying history, and tamper-evident lineage.
- The existing champion rule can select among candidates on a gate set; it does not itself make the detector learn a richer anomaly concept or establish cross-domain generalization.
- The training/evaluation splits described in the existing docs are primarily per-series temporal splits. The vision also needs dataset/series-level isolation to test transfer to unseen data.

### Does it genuinely learn?

**Partly, in a bounded and specific sense.** The learning rounds progressively train detector candidates on more historical data and promote/reject them using validation-like gate results. The registry persists model versions and the active champion. That is more than a dashboard that merely runs algorithms.

**It is not yet the complete continuous-learning system in the vision.** Most of its “learning” is retraining and selecting among a fixed set of detector types/configurations on historical chunks. It does not yet receive a prediction made on unseen data, wait for later ground truth, evaluate that preserved prediction, and then admit the labelled data through a controlled update policy. It also does not establish that the selected strategy generalizes to unrelated new data.

## 6. Recommended target workflow

Keep the current offline pipeline and experiment workflow as the foundation. Add prediction and feedback as separate, linked lifecycles rather than merging them into the final-test workflow.

### Learning / experiment path

1. Register the dataset, series, labels, and immutable input identity.
2. Assign data roles explicitly: training, validation/model selection, final test, or prediction-only.
3. Fit candidate detector/configuration combinations on training data.
4. Select candidates using validation data only; compare at both series and dataset level.
5. Evaluate the selected frozen strategy once on a held-out test set.
6. Store the experiment, exact artifacts, split definitions, metrics, and decision reason.
7. Publish a versioned strategy only after predeclared promotion criteria are met.

### Predictions path

1. User selects/uploads a new series or dataset and an explicit model/strategy version.
2. Validate schema, interval, feature compatibility, and whether the data identity was used in training or selection.
3. Generate scores/alerts without reading ground-truth labels.
4. Save an immutable prediction record and outputs before any labels are loaded for evaluation.
5. If labels are later available, create a separate evaluation record linked to the prediction version; otherwise report “not validated.”
6. Apply a documented feedback-admission policy. Do not silently train on the new series.
7. If eligible, create a new experiment/model version with lineage to its parent, feedback dataset, and evaluation; retain rollback capability.

### Conceptual entities to introduce

These are domain concepts, not a requirement to adopt a specific database immediately:

- `Dataset` / `Series`: source, schema, sampling interval, fingerprint, label state/version.
- `Experiment`: split policy, candidate configurations, selection metric, frozen config, software/dependency identity.
- `ModelVersion` or `StrategyVersion`: artifact, detector type, feature schema, threshold, parent version, validation evidence.
- `Prediction`: immutable input identity, pinned strategy version, timestamp, scores, alerts, and status.
- `Evaluation`: ground-truth reference/version, metrics, evaluation time, and link to the exact prediction.
- `FeedbackUpdate`: admission decision, reason, training lineage, resulting version, and rollback relation.

Start with typed records and atomic local persistence if the application remains single-user/offline. Adopt a database when concurrent workflows, query requirements, or reliability needs justify it; avoid adding infrastructure before the lifecycle and schema are clear.

## 7. Development roadmap

Each phase should preserve current behavior, add focused tests, update `MDs/PROGRESS.md`, and update `MDs/ISSUES.md` only when there is an actual issue/fix. Do not reuse the final test set for tuning or predictions.

| Phase | Develop | Likely existing files / new components | Why and expected result | How to test |
|---|---|---|---|---|
| **0. Baseline and contracts** | Verify current test/lint state; document data roles, labels visibility, stable IDs/fingerprints, and prediction/evaluation invariants. | `MDs/PROJECT_VISION_BLUEPRINT.md`, `MDs/PROGRESS.md`, `src/experiments/runs.py`, `src/datasets/registry.py`; add typed domain definitions only if needed. | Establish a safe baseline and define lifecycle boundaries before implementation. | Run current pytest and Ruff; add contract tests for role transitions and immutable identifiers. |
| **1. Generalization evaluation** | Add series- or dataset-grouped validation (e.g. leave-series-out) alongside existing chronological per-series splits; report pooled and per-series performance and data coverage. | `src/preprocessing/split.py`, `src/experiments/tune.py`, `src/experiments/runs.py`, `src/evaluation/events.py`, dashboard Compare/Final; likely new grouped-evaluation helper. | Measure whether a strategy transfers to unseen series instead of selecting only on in-series history. | Synthetic tests proving held-out series never enters fitting/tuning; NAB grouped-split regression and per-series aggregation checks. |
| **2. Versioned strategy contract** | Define a serializable strategy bundle containing detector, feature schema, sampling assumptions, threshold, alert policy, configuration hash, and compatibility checks. | `src/learning/registry.py`, `src/models/base.py`, `src/config.py`; likely new strategy serialization/validation module. | Allow prediction to pin and reproduce one exact validated strategy. | Round-trip save/load; reject missing, incompatible, or tampered metadata; identical input gives reproducible output where detector is deterministic. |
| **3. Prediction artifact lifecycle** | Add a prediction service that accepts data and an explicit strategy version, does not read labels, and persists scores/alerts before evaluation. | `src/pipeline.py`, `src/datasets/registry.py`, `src/dashboard/app.py`, new `src/predictions/` service and persistence module, new Predictions view. | Deliver the missing core user workflow and preserve what the model predicted at the time. | Assert prediction path cannot access labels; verify artifact has input/version/config identity; verify rerun policy and unlabelled status. |
| **4. Post-prediction evaluation** | Add a separate action to attach/reveal ground truth and evaluate saved predictions without recalculating or overwriting them. | `src/evaluation/events.py`, `src/evaluation/summary.py`, new prediction evaluation/record module, Predictions view. | Support honest delayed validation and preserve the original forecast. | Tests for matching/missed/false alarms and applicable metrics; no labels means no precision/recall/F1; evaluation leaves prediction artifact unchanged. |
| **5. Controlled feedback admission** | Define and implement an explicit policy for whether evaluated data may enter training; preserve accepted/rejected reason, label provenance, parent version, and new model version. | `src/learning/rounds.py`, `src/learning/registry.py`, new feedback/update-policy module and UI controls. | Turn evaluated outcomes into future learning safely and audibly. | Test rejected/unlabelled data cannot update; accepted data is linked to evaluation; training cannot contain held-out test/prediction data before approval. |
| **6. Persistence and lineage hardening** | Move from loosely related files to a repository layer with atomic writes, unique IDs, schema/version fields, and queryable relationships. Choose SQLite or another store only if justified by operational needs. | `src/experiments/runs.py`, `src/learning/registry.py`, new persistence/repository layer and migration tests. | Make history reliable and inspectable as prediction/feedback volume grows. | Crash/partial-write tests, migration tests, uniqueness and lineage checks, concurrent update behavior if applicable. |
| **7. Dashboard integration and operational quality** | Add prediction history/status, strategy selection, label-available evaluation, unvalidated state, feedback decision history, and clear leakage warnings. | `src/dashboard/app.py`, `src/dashboard/common.py`, `src/dashboard/views/`, `src/dashboard/plots.py`; user guide docs. | Make the new architecture understandable and usable without hiding caveats. | Dashboard view tests and manual browser workflow for labelled and unlabelled predictions, duplicate inputs, incompatible series, and errors. |
| **8. End-to-end acceptance** | Validate the complete lifecycle on a training benchmark and a genuinely held-out dataset/series; document limits and operational boundaries. | Relevant modules and tests from prior phases; `MDs/PROGRESS.md`, `MDs/ISSUES.md`, user-facing guide. | Demonstrate the system meets the vision rather than only passing unit tests. | End-to-end test: fit/select → freeze/version → predict without labels → save → attach labels → evaluate → approve/reject feedback → new version with lineage; verify all artifacts are reproducible. |

## 8. Acceptance criteria for the target system

The vision should not be called complete until all of these are true:

- Training, validation, final test, and prediction-only data have explicit and enforced roles.
- Model/configuration selection never uses the final test set.
- The same frozen strategy can be loaded by version and used to reproduce a prediction.
- Prediction artifacts are persisted before labels are used for evaluation.
- Original predictions and evaluations remain immutable when new labels or model versions arrive.
- Unlabelled data never receives ground-truth accuracy metrics.
- Feedback is admitted only by an explicit, recorded policy after evaluation.
- Each new model version records its parent, training data, label provenance, configuration, and promotion decision.
- Generalization is measured on held-out series/datasets, not inferred from a champion score on one dataset.
- Tests cover leakage boundaries, prediction/label separation, reproducibility, persistence, and promotion/rejection behavior.

## 9. Handoff and maintenance rules

- Treat this file as the **target vision and roadmap**, not proof that a feature has shipped.
- Treat the source code and tests as the authority for current behavior; this document can become stale.
- Append completed work and verified test results to `MDs/PROGRESS.md`; do not invent results or claim unrun tests.
- Track actual open problems in `MDs/ISSUES.md` and move resolved entries to its Solutions section according to its existing convention.
- Update this blueprint when the product scope, architecture, data-role policy, or roadmap materially changes.
- Before changing behavior, inspect the relevant implementation and tests. Preserve the existing guarded final-test workflow and labelled/unlabelled honesty rules.
- Current offline scope does not imply streaming, live monitoring, notifications, or production serving. Those require separate requirements and design.
