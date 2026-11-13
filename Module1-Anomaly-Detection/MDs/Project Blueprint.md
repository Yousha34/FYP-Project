# Project Blueprint

This file is the master handoff document for the repository. It is meant for future AI agents, contributors, and maintainers who need to understand the project without reading every file individually. If a new task is performed, relevant findings should be appended here and to the working docs in this folder so the project stays current.

Purpose of this project:
- Build an anomaly detection pipeline for time-series data.
- Use the NAB benchmark as the primary source of labeled datasets.
- Support custom uploaded CSV datasets when labels are present or absent.
- Run a Streamlit dashboard for data selection, exploration, compare, final testing, learning rounds, and model registry workflows.
- Keep the system offline and deterministic for the current module scope.

Repository scope summary:
- Main language: Python
- Primary UI: Streamlit
- Data science stack: pandas, numpy, scikit-learn, plotly
- Testing: pytest
- Linting: ruff
- Main dataset: NAB (`data/raw/NAB`)
- Main artifact directories: `src/`, `tests/`, `experiments/`, `data/`, `MDs/`

---

## 1) Root-level structure

Top-level folders and files:

- `.git/` — Git metadata for the repo.
- `.venv/` — local virtual environment for development.
- `.pytest_cache/` — pytest cache generated during test runs.
- `.ruff_cache/` — ruff cache.
- `data/` — project data, including NAB data and user uploads.
- `experiments/` — experiment runs, selected series metadata, frozen configs, and results.
- `MDs/` — documentation and handoff notes.
- `notebooks/` — project notebooks for analysis and exploration (excluded from ruff checks in `pyproject.toml`).
- `src/` — runtime Python code.
- `tests/` — tests for the pipeline, models, dashboards, and dataset behavior.
- `.gitignore` — Git ignore rules.
- `pyproject.toml` — Python project metadata, pytest config, and ruff config.
- `Requirements.txt` — dependency list (case-sensitive repo file; check for naming consistency with `requirements.txt`).
- `requirements.lock.txt` — locked dependency versions.

Important note:
- Project behavior is designed around `src/` code and dashboard workflows.
- Data files and experiments are treated as runtime artifacts, not application logic.

---

## 2) Core documentation files

### `MDs/PROGRESS.md`
Purpose:
- Build diary of completed work.
- Records current status, done log, design decisions, known limitations, and open items.
- Intended as a time-ordered running history of implementation.

Operational rule:
- When a task is complete, append an entry instead of rewriting earlier history.
- Use this as the human-readable project progress log.

### `MDs/ISSUES.md`
Purpose:
- Stores open issues and their fixes.
- New problems are added to the Issues section.
- Once fixed, the issue is removed from Issues and added to Solutions with root cause and validation details.

Operational rule:
- Do not duplicate the same bug in two places.
- Fixes should include what failed, why it failed, how it was fixed, and how it was validated.

### `MDs/PLAN_DASHBOARD_V2.md`
Purpose:
- Blueprint for the dashboard v2 implementation.
- Contains approved decisions and module goals.
- Defines the system architecture, dashboard pages, data layer, labels behavior, explore/final workflow, and learning rounds.

This file is the executable vision for the dashboard design and should be treated as a design source of truth alongside the code itself.

### `MDs/Project Blueprint.md` (this file)
Purpose:
- Master repository guide for future agents.
- Explains not just the project concept, but the actual repository layout, historical decisions, coding conventions, and handoff patterns.
- Helps a new AI understand the whole project with minimal context.

---

## 3) Source code architecture (`src/`)

The `src/` directory is the operational codebase. It is broken into functional modules.

### `src/__init__.py`
- Package marker.
- Usually empty; keeps the package importable.

### `src/config.py`
Purpose:
- Stores feature configuration and common system settings.
- Defines the default window size behavior and feature columns used by feature builders.
- Central place for model and feature-related defaults.

### `src/pipeline.py`
Purpose:
- Primary end-to-end processing entry for a series and model.
- Coordinates loading, preprocessing, model fitting, threshold calibration, and evaluation.
- Implements the main flow used for one-series anomaly detection runs.

This is one of the most important files to understand for the core pipeline.

---

### Dataset and loader layer

#### `src/datasets/__init__.py`
- Package marker.

#### `src/datasets/labels.py`
Purpose:
- Converts labeled windows from dataset metadata into the internal representation used by the pipeline.
- Handles labelled and unlabelled series logic.

#### `src/datasets/registry.py`
Purpose:
- Lists available datasets, including NAB and any uploaded CSV datasets.
- Determines dataset ids, roots, keys, and categories.
- Supports dynamic series selection in the dashboard.

#### `src/datasets/upload.py`
Purpose:
- Handles uploading user CSV files.
- Validates dataset structure, stores uploads, and registers them for later use by the dashboard.

---

### Dashboard layer

#### `src/dashboard/__init__.py`
- Package marker.

#### `src/dashboard/app.py`
Purpose:
- Main Streamlit app entry point.
- Registers the dashboard pages and launches navigation.
- This is the main UI entry for the whole project.

#### `src/dashboard/common.py`
Purpose:
- Shared dashboard helpers.
- Includes selection state, dataset loading, banner rendering, validation, and reusable logic for many pages.

#### `src/dashboard/explore_logic.py`
Purpose:
- Encapsulates model config defaults, parameter specs, explorer logic, and comparison helpers.
- Centralizes the logic for Explore mode operations.

#### `src/dashboard/plots.py`
Purpose:
- Plot creation utilities for the dashboard.
- Produces time-series charts, score plots, and detection plots used across pages.

#### `src/dashboard/views/`
This folder contains all dashboard screen implementations.

- `src/dashboard/views/data.py` — dataset and series selection, summary panels, whole series plots, labels status, and cleaned series display.
- `src/dashboard/views/explore.py` — validation mode exploring a single model and its settings.
- `src/dashboard/views/compare.py` — compares multiple models over the same validation settings.
- `src/dashboard/views/final.py` — tuning freeze, final test, lock logic, and result tables.
- `src/dashboard/views/learn.py` — learning rounds, champion/challenger decisions, history, and summaries.
- `src/dashboard/views/registry.py` — model registry and experiment metadata views.

---

### Data loading and parsing

#### `src/loaders/__init__.py`
- Package marker.

#### `src/loaders/nab_loader.py`
Purpose:
- Loads NAB series.
- Handles UTC timestamps, deduplication, sorting, interpolation metadata, and label window reading.
- Converts raw CSV data into the regularized format expected by the rest of the pipeline.

This is a foundational file for the entire project.

---

### Preprocessing

#### `src/preprocessing/__init__.py`
- Package marker.

#### `src/preprocessing/clean.py`
Purpose:
- Regularizes raw time-series data onto a consistent time grid.
- Handles gaps, interpolation, and off-grid row treatment.
- Produces metadata about dropped rows and gaps.

#### `src/preprocessing/split.py`
Purpose:
- Splits data into train, validation, and test periods.
- Handles anomaly window masking, boundary exclusion, and train-set anomaly removal.

This file defines the rules that protect the model from leaking future information or anomaly labels into training.

---

### Feature engineering

#### `src/features/__init__.py`
- Package marker.

#### `src/features/build.py`
Purpose:
- Creates feature matrices for model training and scoring.
- Builds rolling statistics, lag features, day/time features, and derived signal values.
- Includes logic to drop unusable short windows and keep track of missing or skipped feature windows.

This is crucial because the detector models assume the feature matrix is aligned and clean.

---

### Models

#### `src/models/__init__.py`
- Package marker.

#### `src/models/base.py`
Purpose:
- Base detector abstractions.
- Contains shared scaling logic and fit/score expectations for the model implementations.

#### `src/models/zscore.py`
Purpose:
- Z-score detector using historical rolling statistics.
- Past-only behavior ensures no future leakage.
- Common baseline model for the project.

#### `src/models/iforest.py`
Purpose:
- Isolation forest implementation.
- Uses a scaled detector base and returns anomaly scores.

#### `src/models/lof.py`
Purpose:
- Local Outlier Factor detector.
- Uses neighborhood-based anomaly scoring.

#### `src/models/ocsvm.py`
Purpose:
- One-Class SVM detector.
- Learns a boundary around normal points and flags outliers.

---

### Scoring and evaluation

#### `src/scoring/__init__.py`
- Package marker.

#### `src/scoring/alerts.py`
Purpose:
- Converts scores into alert events.
- Applies persistence logic (`k`, `n`, cooldown) to reduce noisy alert bursts.
- Produces the alert timestamps used in evaluation.

#### `src/scoring/threshold.py`
Purpose:
- Calibrates the anomaly threshold using normal validation rows only.
- Keeps threshold selection independent from anomaly labels.

---

#### `src/evaluation/__init__.py`
- Package marker.

#### `src/evaluation/events.py`
Purpose:
- Event-based anomaly evaluation.
- Compares alerts against real anomaly windows and computes metrics such as precision, recall, F1, false alarms/day, and median delay.
- Handles both labelled and pooled evaluation logic.

#### `src/evaluation/summary.py`
Purpose:
- Summaries used by the dashboard for banner text and run overviews.
- Converts raw results into compact user-facing narrative statistics.

---

### Learning and registry

#### `src/learning/__init__.py`
- Package marker.

#### `src/learning/registry.py`
Purpose:
- Stores learning/training version metadata.
- Tracks champion/challenger versions and model registry content.

#### `src/learning/rounds.py`
Purpose:
- Implements learning rounds and gating logic.
- Controls how historical data is progressively used to train and validate candidate improvements.

#### `src/learning/view.py`
Purpose:
- Creates summary structures for the learning UI.
- Prepares history graphs, champion summary tables, and registry display logic.

---

### Utilities and helpers

#### `src/timeutil.py`
Purpose:
- Time-related helper utilities.
- Helps infer interval step sizes and coerce time windows correctly.

---

## 4) Tests (`tests/`)

The tests are essential for validating correctness and protecting the pipeline from regressions.

Representative files:

- `tests/test_alerts.py` — alert-building logic and persistence behavior.
- `tests/test_clean.py` — data cleaning and regularization behavior.
- `tests/test_dashboard_plots.py` — dashboard plotting output and figures.
- `tests/test_dashboard_views.py` — Streamlit page behavior and render logic.
- `tests/test_datasets.py` — dataset registry and dataset logic.
- `tests/test_events.py` — event evaluation metrics and pooling.
- `tests/test_explore_logic.py` — explore mode logic and defaults.
- `tests/test_features.py` — feature generation correctness, future-leakage protection, and short-window handling.
- `tests/test_final_guard.py` — final-run guard checks.
- `tests/test_final_support.py` — support logic around final runs and experiments.
- `tests/test_labels.py` — label handling and conversion logic.
- `tests/test_learning.py` — learning rounds and champion gating.
- `tests/test_learning_view.py` — learning summary and registry view logic.
- `tests/test_models_lof_ocsvm.py` — LOF and OCSVM behavior.
- `tests/test_models_sk.py` — scikit-learn detector behavior and scaling logic.
- `tests/test_nab_loader.py` — NAB loader expectations.
- `tests/test_pipeline.py` — end-to-end pipeline integration.
- `tests/test_regression_nab.py` — NAB regression and result stability tests.
- `tests/test_runs.py` — experiment run metadata logic.
- `tests/test_smoke.py` — basic repo smoke test.
- `tests/test_split.py` — train/validation/test splitting logic.
- `tests/test_summary.py` — summary and banner metrics.
- `tests/test_threshold.py` — threshold calibration rules.
- `tests/test_timeutil.py` — time utility functions and step logic.
- `tests/test_unlabelled.py` — unlabelled workflow behavior.
- `tests/test_window_table.py` — per-window result tables.
- `tests/test_zscore.py` — z-score detector behavior.

Operational rule:
- Every meaningful code change should run relevant tests and validate the behavior it alters.
- This project is expected to maintain clean test and lint status before calling a task complete.

---

## 5) Data directory (`data/`)

The `data/` directory holds the project datasets and any uploaded user data.

Likely structure:
- `data/raw/NAB/` — the NAB benchmark clone.
- `data/uploads/` — user-uploaded CSV datasets with metadata and series files.

NAB data contains:
- raw time-series CSV files organized by category
- labels metadata for anomaly windows
- benchmark data used for model evaluation

This project assumes the NAB clone exists locally before running the full dashboard workflows.

---

## 6) Experiments directory (`experiments/`)

Purpose:
- Store configuration, results, and metadata for different experiment runs.
- Keeps a record of selected series, frozen configs, and test outcomes.

Notable runtime files:
- `experiments/selected_series.yaml` — the approved fixed set of selected NAB series.
- `experiments/chosen_config.yaml` — current chosen config for a run.
- `experiments/results/<run>/` — saved run results.
- `experiments/runs/<exp_id>/` — per-experiment run folders.

Important project policy:
- Final runs should be locked and only executed once per configured experiment.
- The project explicitly treats final testing as a single guarded step.

---

## 7) How the project works in practice

### Data selection flow
1. Choose a dataset from NAB or upload a CSV dataset.
2. Select a specific series.
3. Load the data and labels if present.
4. Inspect the cleaned series and summary statistics.

### Pipeline flow
1. `load_series` or upload loader loads raw data.
2. `regularize` ensures a consistent grid and handles gaps.
3. `time_split` partitions the data into train / validation / test.
4. `build_features` generates the feature matrix for model fitting.
5. A model is trained on the training portion with anomaly rows removed from train only.
6. `calibrate_threshold` chooses a threshold based on normal validation rows.
7. Alerts are produced with persistence and cooldown logic.
8. `evaluate_events` scores detection quality using real windows when labels exist.
9. The dashboard displays summary banners, metrics, plots, and tables.

### Explore vs Final modes
- Explore mode is for tuning and understanding behavior on validation data.
- Final mode is a locked workflow with frozen config, one-time test run, and final result review.

### Labels policy
- If labels exist, accuracy metrics like precision, recall, F1, and false alarms/day are allowed.
- If labels are absent, the system does not pretend to have accuracy numbers.
- It instead reports alerts/day and flagged-rate style metrics with explicit honesty.

---

## 8) Design principles in this repo

1. No future leakage in model training.
2. Train only on normal rows; anomaly rows are removed from training when labels are available.
3. Threshold calibration is based on validation normal rows, not anomaly regions.
4. The dashboard is the primary user interface.
5. Final evaluation must be explicit and guarded.
6. Labels are optional, but the system must remain honest when they are unavailable.
7. Learning rounds must use historical chunks and be documented transparently.

---

## 9) Operational conventions for AI agents

If an AI is assigned work on this repository, it should follow these conventions:

- Read the relevant design doc first (`MDs/PLAN_DASHBOARD_V2.md`, `MDs/PROGRESS.md`, `MDs/ISSUES.md`).
- Keep changes small and well-scoped.
- Prefer existing module boundaries instead of adding arbitrary new abstractions.
- Validate with the smallest relevant command: usually a narrow pytest selection or a targeted module test.
- Run lint and relevant tests before considering a task complete.
- Update the docs when the implementation meaningfully changes behavior.

Handoff rule:
- Any major change should be appended to `MDs/PROGRESS.md`.
- Any bug, fix, or caveat should be recorded in `MDs/ISSUES.md` and then moved to a solution note once fixed.
- The project blueprint should be updated when the architecture or workflow changes materially.

---

## 10) Typical commands

Run the dashboard:
- `streamlit run src/dashboard/app.py`

Run the test suite:
- `pytest -q`

Run lint:
- `ruff check .`

Use a virtual environment when working locally.

---

## 11) Project risk and limitations

- The repo is built around the NAB benchmark and not a general-purpose cloud monitoring platform.
- Uploaded CSV datasets can work, but performance depends on the quality and labeling of the input.
- The final run is intentionally one-time and guarded.
- Learning history is only a trend, not absolute proof.
- Some real data edge cases (very short rolling windows, sparse data, hourly data with limited samples) require explicit handling.

---

## 12) Handoff summary for a new AI

If another AI needs to understand the project quickly, it should start with this order:
1. `MDs/Project Blueprint.md` — overview and repo guide
2. `MDs/PROGRESS.md` — what has been implemented and what was decided
3. `MDs/ISSUES.md` — what known issues or constraints exist
4. `src/dashboard/app.py` — main entry point into the product
5. `src/pipeline.py` — end-to-end logic
6. `src/datasets/`, `src/preprocessing/`, `src/features/`, `src/models/`, `src/evaluation/` — actual behavior and implementation details
7. `tests/` — validation and expected outputs

This order reduces confusion and makes it easy to understand how the system is designed and where the real logic lives.

---

## 13) Maintenance reminder

This file should stay synchronized with the repo. When there is major work, append a short update to the project docs and keep the architecture summary honest.

The purpose is simple: any future agent should be able to read these three handoff docs and understand the project from zero to one hundred percent without missing the important details.
