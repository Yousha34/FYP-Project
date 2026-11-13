# PROGRESS.md: Module 01 build status

Historical log: task IDs T00-T23 and D1-D12 refer to earlier planning work. Current handoff
sources are `Project Blueprint.md`, `PROJECT_VISION_BLUEPRINT.md`, `implementation.md`, and
`ISSUES.md`; use source/tests for current behavior.

**Update rule:** jab koi task complete ho (tests pass + ruff clean + commit), neeche "Done log" mein ek entry **append** karein aur "Current status" badal dein. Purani entries na mitayein. Jo naapa/chalaya nahi gaya, uska number yahan na likhein.

The Done log and milestone checklists below are historical. Their unchecked boxes and interim
test counts are not the current backlog/status; use **Current status** and **Current follow-up
candidates** for that.

---

## Current status (verified 2026-11-13)
- **Core scope:** offline anomaly-detection pipeline, Streamlit dashboard, held-out strategy evidence, Predictions, delayed evaluation, feedback-decision/apply services, lineage and lifecycle tests are implemented.
- **Latest validation:** `python -m pytest -q` -> **282 passed**; `python -m ruff check .` -> clean.
- **Remaining user-facing gap:** feedback eligibility/decision/apply is implemented in services and tests, but no feedback controls are exposed on the Predictions dashboard; accepted feedback runs also do not automatically publish a new Predictions strategy.
- **Issues and limitations:** see `MDs/ISSUES.md`; off-grid rows are dropped (not snapped), interval-sensitive alert behavior is open, and the split_v2 holdout has been consumed.
- **Final-test policy:** `nab10_v1` final test ran once on 2026-10-28. Each new final experiment remains tune -> freeze -> one guarded test.

## Environment and repository layout

- Windows, VS Code, PowerShell, Python 3.12.10, venv `.venv`
- Git root: `FYP-Project`; application and its `MDs/` folder are under `Module1-Anomaly-Detection/`.
- The working tree has an untracked `Module1-Anomaly-Detection/run.bat`; it is user-owned and was not changed during documentation work.
- NAB clone: `data/raw/NAB`, commit `ea702d75cc2258d9d7dd35ca8e5e2539d71f3140` (git mein nahi jata)
- Data format (verify ho chuka): CSV columns `timestamp,value`, format `YYYY-MM-DD HH:MM:SS`; labels `data/raw/NAB/labels/combined_windows.json` = `{"folder/file.csv": [[start, end], ...]}`, kuch series ki list khali `[]`

## Run

    streamlit run src/dashboard/app.py     # everything is done from the dashboard
    pytest -q
    ruff check .

Dashboard pages: Data, Explore, Compare, Predictions (label-blind prediction then separate
evaluation), Final (tune, freeze, run the test ONCE), Learning (rounds with
champion/challenger), Registry (what was saved). Feedback service controls are not yet in UI.

The first NAB experiment (`nab10_v1`) was made with the command-line scripts
(`src/experiments/tune.py`, `run_all.py`, `final_test.py --final`). It is complete and locked:
do not re-run those scripts. New experiments are created from the Final page.

---

## Done log (append only)

### T00-T03 Setup: done
- Python, venv, dependencies (`requirements.txt`, `requirements.lock.txt`), `pyproject.toml`, folder skeleton, `.gitignore`, smoke test.
- Note: `Requirements.txt` ka naam `requirements.txt` hona chahiye (git case-sensitive). Confirm karna baqi: rename hua ya nahi.
- Confirm karna baqi: GitHub private repo par push.

### T04 NAB inventory aur series selection: done
- `notebooks/01_nab_inventory.ipynb` bana.
- `experiments/selected_series.yaml` **frozen** (10 series, NAB commit hash andar). Ab badalni nahi.
- Selection rule (model dekhne se pehle, sirf label windows ki jagah par): server-type metric, har series mein kam az kam 1 window val ya test mein (60/20/20 time split).
- Pooled windows: **val 6, test 9** (window position se gini, model result nahi).
- Hataya gaya: `grok_asg_anomaly` (val aur test dono mein koi window nahi, ek window boundary par).
- Duplicate timestamps mile: `ec2_network_in_5abac7` (11), `machine_temperature_system_failure` (12). Loader pehla rakhta hai.

### T05 NAB loader: done
- `src/loaders/nab_loader.py`: `series_key`, `load_series` (UTC index, sorted, duplicates: first kept, count `df.attrs['n_duplicates_dropped']`), `load_windows` (UTC, inclusive, KeyError agar key na ho), `add_point_labels` (sirf plot/EDA ke liye; input mutate nahi hota).
- `tests/test_nab_loader.py`: 5 tests pass. `ruff check .` clean.
- Decision: `notebooks/` ko ruff se exclude kiya (`extend-exclude = ["notebooks"]` in `pyproject.toml`); logic `src/` mein rehta hai.

### T06 Preprocessing (regularize): done
- `src/preprocessing/clean.py`: `regularize` (grid from median step, gaps <= 3 steps interpolated with flag `interpolated`, longer gaps stay NaN with flag `gap`) aur `gap_report`.
- `tests/test_clean.py`: 7 tests pass (total 12). `ruff check .` clean.
- Real data check (10 selected series): sab ka step 5 minute. 2 series (`ec2_request_latency_system_failure`, `ec2_network_in_5abac7`) mein 12-step (1 ghanta) gap aur 1-1 off-grid row drop hui; baqi mein koi gap nahi.
- Decision: off-grid rows snap nahi hotin, drop hotin hain (count `attrs['n_offgrid_dropped']`). README Design decisions mein likhna baqi.

### T07 Time split: done
- `src/preprocessing/split.py`: `time_split` (60/20/20 by position), `normal_mask`, `drop_anomaly_rows` (train only), `windows_in_part` (boundary windows excluded and counted).
- `tests/test_split.py`: 5 tests pass. `ruff check .` clean.
- README Design decisions 1-6 likhi (paste kiye).
- Real data check: 10 series par koi window split boundary par nahi aayi (excluded = 0). Pooled val 6, test 9 windows confirmed.

### T08 Event evaluation: done
- `src/evaluation/events.py`: `evaluate_events` (window-based: precision, recall, F1, false alarms/day, median detection delay in minutes; NaN when undefined; counts returned) aur `pool_events` (pooled from summed counts).
- `tests/test_events.py`: 7 tests pass. `ruff check .` clean.
- Definitions docstring mein fix hain. NAB score optional, abhi nahi banaya.

### T09 Z-score baseline: done
- `src/models/base.py` (`BaseDetector`), `src/models/zscore.py` (`ZScoreDetector`, past-only rolling stats via shift(1), window 288, std==0 clipped, warm-up/gap rows NaN score).
- `tests/test_zscore.py`: 7 tests pass.

### T10 First baseline run: done (sanity check only)
- `src/scoring/threshold.py` (`calibrate_threshold`, normal validation rows only, NaN ignored) + `tests/test_threshold.py` (3 tests). T16 ka function ab hi `src` mein ban gaya; T16 mein sirf tuning baqi.
- `notebooks/03_baseline_first_run.ipynb`: pehli series (`rds_cpu_utilization_cc0c53`) par validation par chali, plot dekha. Test set touch nahi hua.
- Yeh numbers report mein nahi jayenge: ek series, kachche alerts (persistence/cooldown nahi). Note: NAB windows chaudi hain, is liye delay window start se naapi jati hai aur spike se pehle ke chhote alerts bhi "true" ginte hain (limitation).
- Z-score level shift ke baad naye level ko seekh leta hai, alerts band ho jate hain (expected).

## Phase A checklist
- [x] Ek series end-to-end chali (validation)
- [x] Preprocessing, split, events, z-score ke tests pass
- [x] Notebook mein plot aur validation metrics
- [x] `selected_series.yaml` final
- [ ] README Design decisions (confirm; historical checklist only—no application-root README is present in the current snapshot)
- [ ] Sab kuch Git mein committed aur merged (confirm)

### T11 Features: done
- `src/config.py`: `FEATURE_CFG` (windows 1h=12/1d=288 steps, lags 1/2/3/5, min_frac 0.5) aur `feature_columns()`.
- `src/features/build.py`: `build_features` (value, rolling mean/std/min/max/zscore on past-only window, lags, diff_1, sin/cos hour and day-of-week, is_weekend); NaN rows dropped, count in `attrs['n_dropped']`.
- `tests/test_features.py`: 6 tests pass incl. future-leakage test. `ruff check .` clean.
- Decision: maujooda `value` feature hai, rolling stats usay shamil nahi karte. Time features UTC ke hain.

### T12 Scaler aur T13 Isolation Forest: done
- `src/models/base.py`: `ScaledDetector` (StandardScaler detector ke andar, fit sirf train par, score sirf transform; DataFrame ke column names/order fit par yaad aur score par enforce). LOF/OCSVM isi ko use karenge.
- `src/models/iforest.py`: `IForestDetector` (n_estimators=200, seed=config.SEED; score = -score_samples). Shuruati values, tuning T17.
- `tests/test_models_sk.py`: 6 tests pass (scaler mean == train mean, same seed same result, outlier ka score zyada, column order). `ruff check .` clean.
- Note T19 ke liye: train se anomaly rows features ke baad drop; scores features ke index par align.

### T14 LOF aur T15 One-Class SVM: done
- `src/models/lof.py` (`LOFDetector`, n_neighbors=20, novelty=True) aur `src/models/ocsvm.py` (`OCSVMDetector`, rbf, nu=0.02, gamma="scale", optional `max_train` evenly spaced time-order subsample; `n_train_used` record hota hai). Dono `ScaledDetector` par hain, score = -score_samples.
- `tests/test_models_lof_ocsvm.py`: 7 tests pass (interface, length, no NaN, train-only scaler, deterministic, outlier score, subsample). `ruff check .` clean.
- Shuruati values, tuning T17 mein (validation only). OCSVM subsample abhi use nahi hua; zaroorat paray to document karna.
- T16 (`calibrate_threshold`) T10 mein hi ban chuka hai; T16 mein sirf percentile tuning baqi, wo T17 ka hissa hai.

### T18 Alerts: done
- `src/scoring/alerts.py`: `flags_from_scores` (NaN -> False), `persistence` (k of n, default 3 of 5), `cooldown` (default 15 min, exact boundary kept), `severity` (Low/Medium/High; 5 min / 15 min / ratio > 1.5), `build_alerts` (time, score, severity; gap/NaN rows never alert).
- `tests/test_alerts.py`: 8 tests pass. `ruff check .` clean.
- Decision: severity duration = minutes since persistent episode started; fresh alert is Low and escalates. Severity metrics mein shamil nahi.
- Order change: T18 aur T19 pehle, T17 (tuning) baad mein, kyunke tuning pipeline aur alerts par event-F1 se hoti hai.

### T19 Pipeline: done
- `src/pipeline.py`: `run_one(key, model, params, root, eval_on, final, pct, k, n, cool)` (spec mein naam `run_series` tha; `run_one` hi rakha). `DETECTORS` dict: zscore, iforest, lof, ocsvm.
- Flow: load -> regularize -> features -> time_split -> train se anomaly rows drop -> fit (train only) -> val score -> threshold (normal val rows, hamesha val se, test par bhi) -> build_alerts -> windows_in_part -> evaluate_events.
- Guard: `eval_on="test"` bina `final=True` ke `PermissionError`.
- Return dict: series, model, part, threshold, n_boundary, n_train_rows, n_train_anomaly_dropped, metrics, alerts, scores.
- `tests/test_pipeline.py` maujood; total 70 tests pass, ruff clean.
- `evaluate_events` metrics keys (verify hui): n_windows, n_detected, n_alerts, n_true_alerts, n_false_alarms, days, precision, recall, f1, false_alarms_per_day, delay_minutes, delays_minutes.

### T17 Tuning: done
- `src/experiments/tune.py`: 400 validation runs (4 models x grid x 4 percentiles x 10 series), pooled event-F1, tie-break = default config ke qareeb. n_jobs=4 (n_jobs=-1 Windows par BrokenProcessPool se crash hua tha).
- Output: `experiments/results/tuning_20261028_210841.csv`, `experiments/chosen_config.yaml`.
- chosen_config.yaml SHA256: <yahan Get-FileHash ka hash paste karein>
- Test set touch nahi hua. Time taken ~29 s.
- Observations (validation, sirf 6 windows, report mein limitation ke saath): z-score baseline pooled F1 ~0.27 (best), IF ~0.56, LOF ~0.50, OCSVM ~0.48. Farq statistically mazboot nahi (6 windows). Detection delay ~600 min NAB ki chaudi windows ki wajah se; model ki kamzori nahi.
- LOF: kam detected windows par bohat alerts (precision inflated ho sakti hai); Table A mein note.
- chosen_config.yaml SHA256: 381B8ADF650C4171B675171CF715A7A3C6E06C2AE7F7E0C064F5E9492D88D5F6 (test dekhne se pehle note kiya, 28 Oct 2026 21:45)
- Chosen: zscore pct 97; iforest n_estimators 400, pct 99.9; lof n_neighbors 40, pct 99.9; ocsvm nu 0.01, pct 97; alerts k=3, n=5, cooldown 15 min.
- Config ab FROZEN, dobara tuning nahi.

### T20 Experiments: done
- `run_all.py` (val) aur `final_test.py --final` (test, ek baar). `FINAL_TEST_DONE` marker bana. Results: `experiments/results/val_20261028_215206`, `experiments/results/TEST_20261028_215223`. tests/test_final_guard.py: 4 tests (total 74 pass).
- Val run ne tuning ke pooled numbers reproduce kiye (deterministic).
- Table A (TEST, pooled, 9 windows, frozen chosen_config SHA256 381B8ADF...D5F6):
  - zscore: detected 5/9, P 0.197, R 0.556, F1 0.291, FA/day 1.03, delay 515 min
  - iforest: detected 8/9, P 0.866, R 0.889, F1 0.877, FA/day 0.47, delay 565 min
  - lof: detected 6/9, P 0.639, R 0.667, F1 0.653, FA/day 4.68, delay 730 min
  - ocsvm: detected 8/9, P 0.659, R 0.889, F1 0.757, FA/day 7.07, delay 282.5 min
- Limitations: sirf 9 test windows (ek window ~11 pt recall); window-based precision alerts ki tadaad se inflate ho sakti hai; val aur test ranking alag (noise); delay NAB ki chaudi windows ki wajah se; OCSVM/LOF ke FA/day zyada.
- Git abhi nahi: meta.json mein git "no-git-commit-yet".

### T21 Dashboard + T22 CSV export: code likha (manual check baqi)
- `src/dashboard/app.py`: sidebar (series, model, percentile, k, n, cooldown); validation par pipeline (`run_one` via cache); Plotly value plot, label windows shaded, alerts severity colour, gap rows alag, score plot with threshold; metrics panel; alerts table; Table A tab saved TEST CSV se.
- CSV export: alerts (time, score, severity), scores (time, score, value), Table A.
- Logic `src/` mein, dashboard sirf call karta hai. Test sirf saved CSV se dikhta hai, live run nahi.

### PLAN_DASHBOARD_V2.md: approved (31 Oct 2026)
- Goals: dynamic dashboard, dataset upload (labels optional), Explore/Final modes, per-window caught/missed, learning rounds (5 chunks, 3 rounds) with champion/challenger and registry.
- Tasks D1-D12. Koi code abhi nahi likha.
- Current status: Module 1 offline core done (T00-T23); Dashboard v2 shuru hona baqi (D1 next).

### D1 Time-based windows: started (31 Oct / 1 Nov 2026)
- Pehle `tests/test_regression_nab.py` banaya (validation pooled counts + F1 pin: zscore 0.2667, iforest 0.5556, lof 0.4961, ocsvm 0.4764). Code badalne se pehle pass confirm karna hai.
- Phir `config.py`, `features/build.py`, `models/zscore.py` mein windows steps se waqt mein.

### D1 Time-based windows: done
- `src/timeutil.py` (`infer_step`, `to_steps`), `config.py` windows ab waqt mein ("1h", "1D"), `build_features` aur `ZScoreDetector` (default "1D") interval se steps nikalte hain. Int windows purani tarah steps hi rehte hain.
- `tests/test_timeutil.py`: 6 tests; `tests/test_regression_nab.py` NAB val numbers pin (zscore 0.2667, iforest 0.5556, lof 0.4961, ocsvm 0.4764), D1 ke baad bhi pass.
- Total: 81 tests pass, ruff clean.
- Known limitation: lags (1,2,3,5) abhi steps mein hain, interval-aware nahi.

### D2 Labels module: done
- `src/datasets/labels.py`: `point_labels_to_windows` (runs of 1 -> windows, 0/1 validated), `windows_from_label_column`, `parse_windows_csv` (start,end; sorted+merged), `merge_windows`, `resolve_labels(series_csv, windows_csv)` -> (windows, source) with source in {none, label_column, windows_csv}.
- Rule: source "none" = UNLABELLED (no F1/precision/recall); "label_column"/"windows_csv" with [] = labelled, zero anomalies.
- `tests/test_labels.py`: 9 tests. Total 90 pass, ruff clean.

### D2 Labels module: done
- `src/datasets/labels.py` (point labels -> windows, windows CSV, `resolve_labels` -> (windows, source) with source in {none, label_column, windows_csv}). "none" = UNLABELLED, no F1/precision/recall.
- `tests/test_labels.py`: 9 tests.

### D3 Registry + upload: done
- `src/datasets/upload.py`: `validate_upload` (errors/warnings/info, never raises on bad user data; columns, parsable timestamps, numeric values, min 1000 rows, max 50 MB, step inference, duplicates, labels), `save_upload` (NAB-like layout under data/uploads/<name>/: data/<name>/series.csv, labels/combined_windows.json, meta.json; unlabelled = no key in JSON + labels_source "none"; name rules; no overwrite unless asked).
- `src/datasets/registry.py`: `list_nab_series` (+ n_windows, min_windows filter), `list_uploads`, `list_datasets`.
- `tests/test_datasets.py`: 10 tests. Total 100 pass, ruff clean.
- Sanity check (real NAB): 58 series (artificialNoAnomaly 5, artificialWithAnomaly 6, realAWSCloudwatch 17, realAdExchange 6, realKnownCause 7, realTraffic 7, realTweets 10); 52 mein kam az kam 1 window. 6 series ki label list khali = labelled, zero anomalies (unlabelled nahi).
- Bug note: local list `warnings` ne `import warnings` ko shadow kiya tha; module ab `import warnings as pywarnings`.

### D4 Pipeline: labels optional: done
- `labels.py`: `labels_for_series(json, key)` -> (windows, labelled). Key present (even []) = labelled; key/file missing = UNLABELLED.
- `events.py`: `alert_summary` (unlabelled metrics: n_alerts, alerts_per_day, n_scored, n_flagged, flagged_rate; NO precision/recall/F1/false-alarm keys).
- `pipeline.py`: `run_one` uses them; result adds `labelled` and `windows`. Unlabelled: train keeps all rows, threshold from all val rows (limitation: anomalies make threshold higher).
- `tests/test_unlabelled.py`: 6 tests. Total 106 pass, ruff clean, regression test still pass.

### D5 Window table, false alarms, summary: done
- `events.py`: `window_table` (per real window: detected, n_alerts, first_alert, delay_minutes), `classify_alerts` (kind true/false), `false_alarm_list`. Same rules as `evaluate_events` (ends inclusive); consistency tests.
- `src/evaluation/summary.py`: `summarize_run` (banner headline; unlabelled gets no accuracy numbers), `summarize_many` (pools labelled only, counts unlabelled), `data_summary` (rows, interval, gaps, windows per train/val/test, boundary windows).
- `tests/test_window_table.py` (4) + `tests/test_summary.py` (5). Total 115 pass, ruff clean.

### D5 Window table, false alarms, summary: done
- `events.py`: `window_table`, `classify_alerts`, `false_alarm_list`. `src/evaluation/summary.py`: `summarize_run`, `summarize_many`, `data_summary`. Tests: 9 (total 115 pass).

### D6 Dashboard structure + Data page: code likha (manual browser check baqi)
- Purana dashboard `legacy_app.py` mein (chalta hai, D7 tak). Naya `app.py` = `st.navigation` router; pages `views/data.py`, `views/explore.py` (placeholder).
- `plots.py` (series_figure with train/val/test shading, parts_table; tested), `common.py` (load_data cache, validate_bytes, render_banner), Data page (choose NAB series with filters or upload with validation/save; banner; whole-series plot; parts table; windows list; data table + CSV).
- Selection shared via `st.session_state["selection"]`.
- `pyproject.toml`: per-file-ignores `src/dashboard/**/*.py`.
- `tests/test_dashboard_plots.py`: 4 tests. Total 119 pass.

### D6 Dashboard structure + Data page: done (browser check)

### D7 Explore + Compare pages: code likha (browser check baqi)
- `src/dashboard/explore_logic.py`: `run_bundle` (validation only), `build_bundle` (alerts classified true/false, window table, false-alarm list; unlabelled = kind "n/a", no windows), `pooled_table` (accuracy pools labelled only; alerts for all), `window_matrix` (window x model: caught/MISSED), defaults from frozen chosen_config (starting values only).
- `plots.py`: `detection_figure` (green/red real windows = caught/missed, true alerts vs false alarms), `score_figure`, `comparison_bars`.
- Pages: `views/explore.py` (sidebar settings, metrics, plots, per-window table, false alarms, CSVs), `views/compare.py` (multi-series pooled comparison via button, per-window matrix, graph per model). `common.py`: cached `run_explore`, `fmt`.
- Tests: `test_explore_logic.py` (6), `test_dashboard_views.py` (4). Total 129 pass.

### D7 Explore + Compare pages: done (browser check)
- Streamlit par Data, Explore, Compare pages chale, koi traceback nahi.
- Fixes: ruff I001 (imports), PLR0124 (`fmt` ab `pd.isna`), `load_data` mein `df.attrs = {}` (Streamlit Timedelta attrs warning).

### D8 Experiment runs: done
- (pichli entry jaisi) `src/experiments/runs.py` + `tests/test_runs.py` (7 tests). Total 135 pass, ruff clean.
- Verify: `list_experiments()` -> `nab10_v1 final_done True True experiments\results\TEST_20261028_215223` (legacy locked, hash match).
- Test fix: pooled test windows = 2 (1 per series x 2 series), mera comment/number ghalat tha.

### D8 Experiment runs: done (confirm: 135 pass, ruff clean, nab10_v1 locked)

### D9 Final page: code likha (browser check baqi)
- `runs.py` additions: `latest_tuning`, `read_config` (chosen/proposed, legacy-aware), `final_marker`, `final_display_table`.
- `explore_logic.series_coverage` (rows, windows in val/test per series).
- `views/final.py`: create experiment (labelled series only, coverage shown, blocked if pooled val or test windows = 0), state progress, Tune (repeatable until freeze), Freeze (confirm, SHA256 shown, hash re-verified), Run final test (confirm, once), Table A + bar chart + per-series + CSV. Legacy `nab10_v1` read-only (no buttons), its saved Table A shown.
- Page added to `app.py`. `tests/test_final_support.py`: 4 tests. Total 139 pass.

### D9 Final page: [browser check ke baad confirm karein]

### D10 Learning module: done
- `src/learning/registry.py` (versions per run: one joblib per series + meta.json, active.txt, load_champion) aur `src/learning/rounds.py`.
- Learning sirf pehle 80% data par (test part kabhi nahi chhoota), 5 chunks, 3 rounds: round r trains C1..Cr, gate C(r+1), report C(r+2). Round 1 = no gate (pehla champion).
- Gate (fixed in advance): labelled = pooled gate F1 >= champion AND false alarms/day <= champion*1.10 (0 windows in gate chunk -> champion kept); unlabelled = flagged rate in 0.1%-3% band AND alerts/day <= champion*1.10, marked UNVERIFIED. Decision pooled over series; models per series.
- Threshold: har model ka apna, gate chunk ke normal rows se (gate chunk par hi gate metric = limitation; report chunk clean).
- zscore excluded (stateless). Models: iforest, lof, ocsvm.
- Output: experiments/learning/<run_id>/ (config.json, history.csv, rounds.json, registry/v1..v3, active.txt).
- `tests/test_learning.py`: 8 tests incl. 2 leakage tests (test part change = no difference; last-chunk change = rounds 1-2 unchanged). Total 147 pass.

### D10 Learning module: done (confirmed)

### D11 Learning + Registry pages: code likha (browser check baqi)
- `src/learning/view.py`: `history_display`, `learning_headline` (honest one-liner: trend not proof; unlabelled = no accuracy), `registry_table` (versions, ACTIVE champion, decision, reason), `per_series_table`.
- `plots.py`: `history_figure` (labelled: F1/recall + false alarms/day per round; unlabelled: alerts/day only).
- Pages: `views/learn.py` (start run with progress, headline, history graph, round table, per-series, settings, CSV), `views/registry.py` (experiments table with state/hash, learning versions + meta JSON). Added to `app.py`.
- Caveat shown in UI: report chunk differs per round, so history is a trend, not proof.
- `tests/test_learning_view.py`: 6 tests. Total 153 pass.

### D11 Learning + Registry pages: done (153 tests pass, ruff clean)

### D12 Docs and final checks: done
- GUIDE.md rewritten for the new dashboard; README Run / Design decisions (8-11) / Limitations updated.
- `legacy_app.py` removed (superseded by Explore, Compare, Final).
- `.gitignore`: data/uploads/, experiments/learning/.
- Final: ruff clean, 153 tests pass, requirements.lock.txt refreshed.

### Coarse-step feature crash: done
- Hourly series par `1h` window 1 step ban kar `min_periods 2 must be ≤ window 1` deti thi. Final/Learning isi par girte the.
- Fix: 2 samples se chhoti rolling window skip (`build_features`); z-score daily window 2 samples tak widen. Detail: `MDs/ISSUES.md`.

### P0-T1 Baseline aur characterization: done (9 Nov 2026)
- Baseline: pytest 155 passed (30.5 s),P0 tests ke baad 162 passed, ruff clean. (Purana 153 ka number stale tha: coarse-step fix ke 2 naye tests.)
- MDs/ mein: implementation.md, ISSUES.md, PROGRESS.md, Project Blueprint.md, PROJECT_VISION_BLUEPRINT.md. PLAN_DASHBOARD_V2.md MDs/ mein nahi (location confirm karna baqi).
- tests/test_p0_characterization.py: maujooda behaviour pin kiya (desired nahi):
  (1) boundary window ke andar ka alert false alarm ginta hai (windows_in_part ke baad),
  (2) cooldown hourly data par beasar, severity hourly par pehle step ke baad High (alert rules interval-aware nahi),
  (3) hourly series chaaron detectors ke saath run_one se chalti hai.
Teeno tests pass: boundary-alert aur interval-aware masle asli hain (ab chala kar confirm), hourly end-to-end theek.

### P1-T0 Boundary-window fix + khali-part guard: done (9 Nov 2026)
- split.split_windows, events.drop_alerts_in_windows; pipeline.run_one aur learning.rounds.eval_on_chunk mein alerts of excluded windows nikalte hain. run_one result mein naya key alerts_excluded.
- tests/test_boundary_alerts.py (6 tests, run_one aur learning gate ke raaste dono). Purana boundary characterization test hataya.
- Verify: pytest 167 passed, ruff clean. NAB regression aur nab10_v1 numbers unchanged.
- P1-T1 ke faislay (aap ne mujh par chhode): min 2000 rows, artificial series supported-rule se bahar (sirf report), supported = selection set aur holdout dono par pooled F1 >= zscore aur FA/day <= zscore*1.10. Selection/holdout: 5-minute non-NAB10 series ka seeded (42) category-stratified split, region 60-100%, policies T (NAB-10 se pooled fit) aur A (series ka 40% fit + 20% calibration + 40% eval).
- implementation.md: P0-T1 COMPLETED, P1-T0 COMPLETED. Agla: P1-T1.
- Learning wale test ke pehle version mein expectation ghalat thi (persistence ki tail se window ke baahar ek alert aata hai, 962..977 par 5 excluded + 1 baahar). Test ki label window 950..985 kar di; fix mein koi badlaav nahi.

### P1-T1a Generalization split: done (9 Nov 2026)
- src/experiments/generalization.py: read_source_keys, series_table, assign_groups, split_hash, build_split (pure), save_split (no overwrite), load_split (hash verify).
- Eligible: labelled (>=1 window), not NAB-10, interval 5 min, >= 2000 rows. Seed 42, stratified by category, per-category rng (seed + category name).
- tests/test_generalization_split.py (7 tests). Verify: pytest <N> passed, ruff clean.
- Real split abhi save nahi hua; pehle series/windows ginti dekhi jayegi.
- implementation.md: P1-T1a COMPLETED. Agla: P1-T1b (policies T/A + zscore baseline + supported rule).

### P1-T1a Generalization split: done (9 Nov 2026)
- src/experiments/generalization.py (build_split pure, save/load with SHA256), tests/test_generalization_split.py (7 tests). Verify: pytest <N> passed, ruff clean.
- Real split (seed 42, min 2000 rows, 5-min, stratified): 29 series / 58 windows. selection 15 series / 25 windows; holdout 14 series / 33 windows. Saved: experiments/generalization/split_v1/split.json, sha256 4cb2d9e97d1b0656fc59135a9e13c6f98480269a8dc17309cbedb39520140809.
- Excluded (13, wajah split.json mein): 10 coarse-interval (adexchange 6, ambient, nyc_taxi, TravelTime 2), 3 chhoti (<2000 rows).
- Limitation: tweets holdout ki 33 mein se 17 windows; server-type (AWS+knowncause) sirf ~6 (selection) aur 10 (holdout). Supported rule mein tweets-ke-baghair pooled bhi dekha jayega.
- implementation.md: P1-T1a COMPLETED. Agla: P1-T1b (policies T/A + zscore baseline + supported rule).

### P1-T1b Policies T/A + zscore baseline + verdict: code done, selection run (9 Nov 2026)
- src/experiments/gen_policies.py, tests/test_gen_policies.py (5 tests). pytest 179 passed, ruff clean (RUF059 fix: _det).
- Selection set (15 series, 5-minute, layout A: fit 0-40%, calibration 40-60%, eval 60-100%). Evaluation region mein sirf 8 windows (real 6, no_tweets 3).
- Policy T (NAB-10 se pooled fit): iforest 0 alerts; lof 768 alerts (1 sahi); ocsvm 573 alerts (0 sahi). Wajah: series-wise scale/level alag. Faisla: T drop, holdout par nahi chalega.
- Policy A real: iforest F1 0.480 FA/day 0.649; lof F1 0.527 FA 1.245; ocsvm F1 0.375 FA 6.012; baseline zscore F1 0.247 FA 0.869.
- Verdict: A+iforest mixed (real ok, no_tweets FA/day 2.135 > 0.84*1.1), A+lof/ocsvm not supported, T sab not supported.
- Limitation: 3-6 windows par verdict saboot nahi, ishara hai. Baseline zscore precision 0.1 (kamzor baseline).
- Agla: layout badalne ka faisla sirf window ginti par (metrics par nahi) record kar ke, phir dobara selection run, phir holdout freeze/ek baar.

### P1-T1c split_v2 + layout badla: done (10 Nov 2026)
- Data-quality rule (sirf timestamps par): >5% off-grid rows wali series eligible nahi. 4 traffic series hati (speed_6005 83.6%, occupancy_6005 75.0%, speed_t4013 74.5%, occupancy_t4013 74.4%); baaqi <= 0.3%. split_v1 save hi rehta hai (hash valid). Naya: experiments/generalization/split_v2/split.json, sha256 <split_v2 ke output se paste karein>.
- Policy T drop (selection par iforest 0 alerts, lof 768 / ocsvm 573 alerts, lagbhag sab false).
- Policy A layout: fit 0-30%, calibration 30-45%, eval 45-100% (pehle 40/20/60). Wajah: eval region mein sirf 8 windows thin; faisla sirf window ginti par, metrics dekh kar nahi. Purane nateeje selection_<ts> folder mein.
- tests: split mein off-grid (jitter) test, gen_policies layout/expectations update. python -m pytest: 179 passed, ruff clean. (pytest.exe Application Control se block, python -m pytest istemal karein.)

### P1-T1c selection run (split_v2, layout 30/15/45): (10 Nov 2026)
- split_v2 sha256 8b4b3b81217f31074921fbe49c0d7d9ff969c7bba135fdb81ed2b07fed0aea58. Selection 12 series / 19 windows; holdout 13 series / 33 windows. Evaluation region mein selection ki 10 windows (tweets 5, AWS+knowncause 3, artificial 2).
- Policy A, pooled: real (9 series, 8 windows): iforest F1 0.568 FA/day 1.107; lof 0.675 / 1.952; ocsvm 0.403 / 10.835; zscore 0.351 / 1.199. no_tweets (5 series, 3 windows): iforest 0.508 / 3.425; lof 0.403 / 4.181; ocsvm 0.280 / 17.151; zscore 0.535 / 1.110.
- Verdict: A+iforest mixed (real ok, no_tweets FA/day 3.4 vs 1.1), A+lof / A+ocsvm not supported.
- Padhna: iforest ki jeet tweets (36 vs 149 false alarms) se aati hai; server-type 3 windows par iforest 145 false alarms vs zscore 47. Server windows sirf 3 hain, to ishara hai, saboot nahi.
- Faisla: tuning nahi (3 windows par overfit). Holdout par sirf A+iforest aur baseline A+zscore, ek baar, wahi rule. Verdict "supported" -> strategy "supported (holdout)", warna "unproven".
- Code: gen_policies.run_holdout (marker HOLDOUT_DONE, selection run zaroori, baseline zaroori, config hash verify). python -m pytest <N> passed, ruff clean.

### P1-T1d Holdout (split_v2, policy A, layout 30/15/45): done, ek baar (10 Nov 2026)
- Holdout 13 series / 33 windows; evaluation region mein 14 windows. HOLDOUT_DONE marker bana (experiments/generalization/split_v2/). Config: frozen nab10_v1.
- Pooled real (10 series, 11 windows): A+iforest F1 0.149, FA/day 4.483; A+zscore F1 0.393, FA/day 1.109. no_tweets (AWS, 5 series, 4 windows): iforest F1 0.128, FA/day 21.531; zscore F1 0.658, FA/day 0.732.
- Category: tweets iforest F1 0.663 (4 FA) vs zscore 0.259 (183 FA); AWS iforest 853 FA vs zscore 29; artificial iforest 0.431 vs zscore 0.629.
- Verdict: A+iforest NOT SUPPORTED (dono subsets fail). Selection par bhi ishara tha (server windows par iforest 145 FA vs zscore 47).
- Wajah (andaza, unverified): fit-once on first 30% + regime/level shift on server metrics -> baad ke scores threshold se oopar, sustained alerts. Zscore rolling window se adapt karta hai.
- Policy T (transfer): selection par nakaam (iforest 0 alerts, lof/ocsvm hazaron false alarms). Drop.
- Faisla: holdout ab consumed; usko dekh kar design nahi badlega. Default strategy = adapt + zscore, label "baseline (no better model proven)"; iforest = "experimental, not supported on server metrics". Naya holdout baad mein: 17 chhodi series (10 coarse, 4 traffic, 3 chhoti) jab alert rules interval-aware aur off-grid snapping ho.
- Predictions mein warning (nateeje par fit nahi): alerts/day bohat zyada ho to "alert storm".
- Limitations: holdout par 14 windows, 4 server-type; per-series noise zyada. Delay ~500-670 min NAB ki chaudi windows ki wajah se.
- implementation.md: P1-T1 COMPLETED. Agla: P1-T2 + P2-T1 (strategy = recipe).

### P1-T2 + P2-T1 Strategy (recipe) : done (10 Nov 2026)
- src/predictions/__init__.py, src/predictions/strategy.py, tests/test_strategy.py. Strategy = recipe (detector, percentile, alert policy, layout 30/15/45, feature cfg, interval 5 min, min rows 2000, max off-grid 5%, execution policy "adapt"); koi fitted model artifact nahi (threshold prediction ke waqt, P3 record mein).
- recipe_hash (evidence/status/parent hash se bahar), validate_strategy, validate_strategy_for_series (interval/rows/off-grid), series_meta (labels nahi padhta; test se pin), immutable save (atomic, FileExistsError), load (hash/unknown field/invalid -> ValueError), list (corrupt file raise).
- Evidence result files se padhi jati hai (evidence_from_split_dir), status holdout verdict se: supported / mixed->experimental / not supported->not_supported; zscore explicit baseline.
- Shipped: adapt_zscore v1 (baseline), adapt_iforest v1 (<status output se>). experiments/strategies/.
- python -m pytest <N> passed, ruff clean.
- implementation.md: P1-T2 COMPLETED, P2-T1 COMPLETED (recipe design; learning/rounds.py ko nahi chheda, uske versions "historical, non-deployable" hain). Agla: P3-T1 (prediction record + store).

### P3-T1 Prediction / Evaluation / Feedback records + store: done (10 Nov 2026)
- src/predictions/types.py (PredictionRecord, EvaluationRecord, FeedbackRecord, new_id), src/predictions/store.py (PredictionStore, StoreError), tests/test_predictions.py.
- Layout: experiments/predictions/<prediction_id>/{prediction.json, scores.csv, alerts.csv, evaluations/, feedback/}. Lifecycle created -> completed|failed (ek tarfa); outputs pehle, manifest aakhir mein; scores/alerts ke SHA256 manifest mein, read_outputs verify karta hai.
- Evaluation sirf completed prediction par, aur prediction ki files byte-identical rehti hain (test). Unlabelled evaluation mein accuracy keys rakhna ValueError. Feedback ke liye maujood evaluation zaroori.
- Corrupt JSON / hash mismatch / ajeeb folder / path escape: StoreError (kabhi khali list nahi).
- python -m pytest <N> passed, ruff clean.
- implementation.md: P3-T1 COMPLETED. Agla: P3-T2 (label-blind prediction service).

### P2-T1 Strategy object: done (10 Nov 2026)
- src/predictions/strategy.py, tests/test_strategy.py. Strategy = recipe (detector+params, percentile, alert policy, layout, feature config, interval, min rows, max off-grid, execution policy). recipe_hash mein evidence/status/parent shamil nahi; versions immutable.
- Builtin: adapt_zscore v1 (baseline), adapt_iforest v1 (not_supported); status holdout evidence se nikla, haath se nahi likha.
- implementation.md: P2-T1 COMPLETED.

### P3-T1 Prediction / Evaluation / Feedback records + store: done (10 Nov 2026)
- src/predictions/types.py, src/predictions/store.py, tests/test_predictions.py (17 tests).
- Layout: experiments/predictions/<prediction_id>/{prediction.json, scores.csv, alerts.csv, evaluations/, feedback/}. Lifecycle created -> completed|failed (ek tarfa); outputs pehle, manifest aakhir mein; SHA256 verify read par.
- Evaluation sirf completed prediction par, prediction files byte-identical (test). Unlabelled evaluation mein accuracy keys ValueError. Corrupt/tampered/stray folder: StoreError.
- python -m pytest: 223 passed, ruff clean.
- implementation.md: P3-T1 COMPLETED. Agla: P3-T2.

### P3-T2 Label-blind prediction service: done (10 Nov 2026)
- src/predictions/service.py (predict_series, IncompatibleSeries), tests/test_predictions_service.py.
- Prediction sirf 45-100% region par; fit/threshold ke liye gen_policies.fit_adapt (wahi jo evaluate hua). Strategy id/version/hash record par pin.
- Labels na padhe jate hain na path mein hain (test: labels/ folder ghayab + labels_for_series boom). Incompatible series: koi record nahi; compute crash: failed record (error ke saath).
- python -m pytest <N> passed, ruff clean.
- implementation.md: P3-T2 COMPLETED. Agla: P3-T3 (Predictions Streamlit page).

### P3-T2 Label-blind prediction service: done (11 Nov 2026)
- src/predictions/service.py (predict_series, IncompatibleSeries), tests/test_predictions_service.py (8 tests).
- Prediction sirf 45-100% region par; fit/threshold gen_policies.fit_adapt se (wahi jo evaluate hua). Strategy id/version/hash pinned.
- Labels na padhe jate hain na path mein hain (test: labels/ folder ghayab + labels_for_series boom). Incompatible series: koi record nahi; compute crash: failed record.
- python -m pytest: 231 passed, ruff clean.
- implementation.md: P3-T2 COMPLETED. Agla: P3-T3.

### P3-T3 Predictions page: done (11 Nov 2026)
- src/dashboard/views/predictions.py, src/dashboard/predictions_logic.py, app.py mein page register, tests/test_dashboard_predictions.py.
- Page labels na padhta hai na dikhata hai (common.load_data istemal nahi). Series + version-pinned strategy chuno; compatibility ki wajah dikhti hai. Banne ke baad id, hash, policy, scored points, alerts aur "Not validated". History saved files padhti hai, dobara compute nahi.
- Errors (incompatible, model crash, store kharab) screen par. ALERT_STORM_PER_DAY=20 sirf be-tune UI hint hai.
- python -m pytest <N> passed, ruff clean; browser check: <haan>.
- implementation.md: P3-T3 COMPLETED. Agla: P4-T1 (delayed evaluation).

### P4-T1 Evaluate a stored prediction: done (12 Nov 2026)
- src/predictions/evaluation.py (evaluate_prediction, evaluate_from_nab, labels_fingerprint), tests/test_prediction_evaluation.py.
- Evaluation sirf saved scores/alerts par (hash verify), model dobara nahi chalta. Wahi window semantics: boundary windows aur un ke andar ke alerts bahar, bahar wali windows n_windows_outside mein.
- labels=None (unlabelled, sirf alert counts) aur labels=[] (labelled, zero anomalies) alag. Naive timestamp reject. Labels ka sha256 record par.
- Idempotent: same prediction + same labels = purani evaluation; labels badle = nayi. Prediction ki files byte-identical (test).
- python -m pytest <244> passed, ruff clean.
- implementation.md: P4-T1 COMPLETED. Agla: P4-T2 (evaluation ka display).

### P4-T2 Evaluation display and history: done (12 Nov 2026)
- src/dashboard/views/predictions.py (Evaluation section), src/dashboard/predictions_logic.py (evaluation_kind, metric_rows, provenance_rows), tests/test_dashboard_evaluation.py.
- Prediction ke baad "Attach labels from this dataset" button; labels sirf yahan padhe jate hain. Chaar halatein alag: labelled, labelled-empty, labelled-par-period-mein-koi-window-nahi, unlabelled ("Not validated", koi accuracy nahi).
- Na naapi gayi metric "undefined" dikhti hai, kabhi 0 nahi. Provenance table: evaluation id, label source, labels sha256, strategy id/version/hash. Kam windows (<10) ka note.
- Naye labels = nayi evaluation, purani file byte-identical (test). Fail ho to error dikhta hai aur kuch save nahi hota.
- python -m pytest <251> passed, ruff clean; browser check: <haan>.
- implementation.md: P4-T2 COMPLETED. Agla: P5-T1 (feedback policy).

### P4-T2 Evaluation display and history: done (12 Nov 2026)
- src/dashboard/views/predictions.py (Evaluation section), src/dashboard/predictions_logic.py (evaluation_kind, metric_rows, provenance_rows), tests/test_dashboard_evaluation.py.
- Prediction ke baad "Attach labels" button; labels sirf yahan padhe jate hain. Chaar halatein alag (labelled / labelled-empty / koi window period mein nahi / unlabelled "Not validated"). Na naapi gayi metric "undefined", kabhi 0 nahi. Provenance table. Naye labels = nayi evaluation, purani byte-identical.
- Tests ke dauran 3 masle theek kiye: VIEW ka absolute path (parents[1]), UI message se "real anomaly" wording hatai, ruff ISC004 (KIND_TEXT mein explicit parentheses).
- python -m pytest sab pass, ruff clean.
- implementation.md: P4-T2 COMPLETED. Agla: P5-T1.

### P5-T1a Feedback eligibility and decision gate: done (12 Nov 2026)
- src/predictions/feedback.py (assess_feedback, decide_feedback, protected_series), FeedbackRecord ke naye fields (actor, update_mode, labels_sha256, target strategy, checks) types.py mein, tests/test_feedback.py.
- Gate 9 checks karta hai: unlabelled/baghair labels hash nahi, protected series (NAB-10 + consume holdout) nahi, wahi strategy version, declared update mode, dataset match, ek evaluation ek accept. Har faisla (rejected bhi) checks ke saath save. Prediction/evaluation byte-identical.
- P5-T1b baqi: accepted faisle se nayi learning run (learning API dekh kar), aur promotion se pehle alag validation.
- python -m pytest <262> passed, ruff clean.
- implementation.md: P5-T1 PARTIAL (a done). Agla: P5-T1b.

### P5-T1 Feedback eligibility, decision and learning link: done (12 Nov 2026)
- (a) src/predictions/feedback.py (assess_feedback 10 checks, decide_feedback, protected_series), FeedbackRecord ke naye fields, tests/test_feedback.py (28 tests ke saath predictions).
- (b) src/predictions/feedback_learning.py (apply_feedback), PredictionStore.read_feedback/link_feedback (ek tarfa), evaluation.labels_hash, rounds.run_learning(feedback=...) provenance, tests/test_feedback_learning.py.
- Accepted faisla hi naya learning run bana sakta hai (config.json mein feedback provenance); chalane se pehle labels ka hash dobara verify; ek faisla ek run; strategy/prediction/evaluation nahi badalte. Naya model apne gate chunk par parakha jata hai (round r train, chunk r+1 gate).
- Zaroori hadd (honest): zscore stateless hai (check model_has_training_step usay reject karta hai), aur adapt_iforest holdout par not_supported hai. Rasta bana aur test hua, lekin koi learnable strategy abhi baseline se behtar sabit nahi: "system behtar hua" ka dawa nahi.
- update mode sirf refit_normal_rows (recalibrate_threshold implement nahi, hata diya).
- python -m pytest <269> passed, ruff clean.
- implementation.md: P5-T1 COMPLETED. Agla: P5-T2 (lineage aur rollback).

### P5-T2 Model lineage and rollback: done (12 Nov 2026)
- registry.py: save_version ab artifact SHA256 meta mein likhta hai; verify_version, activate (atomic active.txt + sirf-append active_log.jsonl), promote_version, rollback_active, check_lineage, lineage_table, RegistryError. rounds.py: meta mein parent_version, n_train_chunks, gate_chunk, feedback provenance, promotion; run ke aakhir mein activate(action="run_end"). tests/test_registry_lineage.py.
- Promotion ke liye evidence (passed, reason, validation_chunk) lazmi aur validation chunk training chunks se bahar. Rollback sirf pehle ke champion/kabhi-active version par; sirf active reference badalta hai, koi version delete/rewrite nahi, history log mein mehfooz.
- Hash-rahit (purane) versions promote/rollback se block (historical/non-deployable).
- Registry page par lineage ka display abhi baqi (views/registry.py chahiye).
- python -m pytest <281> passed, ruff clean.
- implementation.md: P5-T2 COMPLETED (UI wiring baqi). Agla: P6-T1.

### P5-T2 Registry page lineage display: done (12 Nov 2026)
- views/registry.py mein Lineage jadwal (parent, decision, state, feedback id, artifact hash ki halat) aur append-only active history; kharab lineage st.error mein.

### P6-T1 Complete lifecycle verification: done (12 Nov 2026)
- tests/test_e2e_lifecycle.py: 8 qadam ek test mein (historical train -> strategy freeze -> label-blind prediction -> hashes pehle -> labels baad mein, metrics saved alerts se -> unlabelled aur protected reject -> accept -> naya learning run (lineage) + promotion/rollback -> purani prediction/evaluation/strategy/historical run byte-identical).
- Docs: GUIDE.md ka naya section, ISSUES.md ke naye limitations likhe.
- python -m pytest <282> passed, ruff clean; browser walkthrough: <haan>.
- implementation.md: P6-T1 COMPLETED. **12 of 12 tasks complete.**

### Documentation synchronization and current verification: done (13 Nov 2026)
- Reconciled all six `MDs/` files against current source, persisted experiment artifacts, and this progress history.
- Corrected stale Predictions/feedback roadmap status, dashboard page list, project paths, status claims, and remaining gaps. Historical diary entries above are retained; their test counts are not current suite counts.
- Verified from `Module1-Anomaly-Detection/`: `python -m pytest -q` -> 282 passed; `python -m ruff check .` -> clean.












---
## Design decisions
1. Split 60/20/20 by time (row position, on the regularized series), same for all series.
2. Anomaly-window rows are removed from train only (model learns normal data). Applies equally to all models.
3. Threshold is calibrated on normal validation rows only (`normal_mask`).
4. Windows crossing a split boundary are excluded from evaluation and counted/logged.
5. The test set is not touched until the single final run (T20).
6. Off-grid timestamps are dropped, not snapped (count in `attrs['n_offgrid_dropped']`).
8. Labels are optional. A series is labelled if its key is in the labels JSON (an empty list means zero anomalies); otherwise it is unlabelled and no precision/recall/F1 is ever shown.
9. Explore mode uses the validation part only. Final mode: tune (validation) -> freeze (SHA256) -> test once; the hash is re-checked before the test and a crash leaves no marker.
10. Feature and z-score windows are time-based (1 hour, 1 day) and converted to steps from the data interval.
11. Learning: first 80% of each series only (test never used), 5 chunks, 3 rounds. Round r trains on chunks 1..r, gate chunk r+1, report chunk r+2. A challenger replaces the champion only if its pooled gate F1 is not lower and false alarms/day are at most 10% higher (unlabelled: flagged-rate band 0.1%-3%, marked UNVERIFIED).

## Known limitations (current; see also `ISSUES.md`)

- The frozen NAB-10 test contains only 9 windows; the independent split_v2 holdout has also been consumed. Treat small-sample metrics as noisy, not as proof of deployment performance.
- NAB is a benchmark, not live server data; this application is offline.
- Learning rounds report on different chunks, so their history is descriptive, not a controlled trend. Gate and threshold share a chunk; report is on a separate chunk.
- Uploaded labels depend on user-provided ground truth; without labels only detector-output counts/rates are valid.
- Prediction/feedback workflow has service support, but feedback controls are not yet present in the dashboard and no new strategy is automatically published.

## Current follow-up candidates

- [ ] Predictions page par feedback eligibility, accept/reject aur apply-to-learning controls add karein; explicit confirmation/provenance dikhayein.
- [ ] Accepted feedback learning run se compatible, evidence-backed strategy recipe publish karne ka separate guarded workflow design karein. Abhi learning versions aur prediction strategies alag registries hain.
- [ ] Naye, untouched held-out data par strategy/policy evaluate karein; `split_v2` holdout dobara use na karein.
- [ ] Off-grid snapping ko optional, measured tolerance ke saath consider karein; current default behavior aur frozen benchmark results ko na badlein.
- [ ] Alert `k/n`, cooldown aur severity ko non-5-minute intervals par consistent banane ka design/test karein.
- [ ] Predictions evaluation UI mein mean/median delay label ko underlying median calculation ke saath align karein.
- [ ] Git/remote/PR status ko task ka hissa samajh kar verify karein; documentation updates se commit/push assume na karein.

---

### GUIDE.md: done
- Aam insaan ke liye guide (structure, file locations, setup/run, dashboard use, pipeline flow, Table A, troubleshooting, glossary).

## Handoff notes

1. Read `Project Blueprint.md`, `PROJECT_VISION_BLUEPRINT.md`, `implementation.md`, and
   `ISSUES.md`, then inspect the relevant code/tests.
2. Preserve the final-test and consumed-holdout artifacts; never rerun them as documentation
   checks.
3. Use current code/tests over old diary entries. The dated Done log is historical and includes
   interim/placeholder test counts.
4. Run checks from `Module1-Anomaly-Detection/`; record only test/lint outcomes actually run.
5. Keep live monitoring, notifications, and hosted serving out of scope unless requirements are
   explicitly added.

---

### Documentation handoff update: 2026-11-08
- `MDs/Project Blueprint.md` created as the master repo overview for future AI agents.
- This file explains the purpose, folder layout, source modules, test suite, experiment lifecycle, and the expected handoff workflow.
- Any future agent working in this repo should append findings to `PROGRESS.md`, `ISSUES.md`, and this blueprint when significant work is done.
