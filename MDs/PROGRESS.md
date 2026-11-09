# PROGRESS.md: Module 01 build status

Spec: `MODULE1_BUILD.md` (task definitions T00-T23). Rules: `CLAUDE.md`.
Yeh file **handoff** ke liye hai: kisi bhi AI ko `MODULE1_BUILD.md` + `PROGRESS.md` dein, wo samajh jayega ke kahan tak kaam hua.

**Update rule:** jab koi task complete ho (tests pass + ruff clean + commit), neeche "Done log" mein ek entry **append** karein aur "Current status" badal dein. Purani entries na mitayein. Jo naapa/chalaya nahi gaya, uska number yahan na likhein.

---

## Current status
- **Last completed task:** D12 (Dashboard v2 complete: dynamic data, labels optional, Explore/Compare/Final, Learning, Registry).
- **Issues log:** `MDs/ISSUES.md`. Coarse-step crash (`min_periods 2 must be ≤ window 1`) fixed; detail wahan Solutions mein.
- **Next:** git commit + tag + push (abhi tak koi git kaam nahi hua), phir Module 1 live mode (alag md).
- **Test set:** nab10_v1 ka final test 28 Oct 2026 ko ek baar chala; naye experiments ka final test sirf dashboard se, har ek ke liye ek baar.

## Environment

- Windows, VS Code, PowerShell, Python 3.12.10, venv `.venv`
- Repo: `fyp-anomaly` (Desktop par), git par abhi kaam nahi hua (module ke baad karenge)
- NAB clone: `data/raw/NAB`, commit `ea702d75cc2258d9d7dd35ca8e5e2539d71f3140` (git mein nahi jata)
- Data format (verify ho chuka): CSV columns `timestamp,value`, format `YYYY-MM-DD HH:MM:SS`; labels `data/raw/NAB/labels/combined_windows.json` = `{"folder/file.csv": [[start, end], ...]}`, kuch series ki list khali `[]`

## Run

    streamlit run src/dashboard/app.py     # everything is done from the dashboard
    pytest -q
    ruff check .

Dashboard pages: Data (choose or upload a series), Explore (one model vs real anomalies),
Compare (all models), Final (tune, freeze, run the test ONCE), Learning (rounds with
champion/challenger), Registry (what was saved).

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
- [ ] README Design decisions (confirm)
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

## Known limitations (README mein bhi jayengi)

- Val mein sirf 6 windows: tuning (T17) noisy hogi, grid chhota rakhna.
- Test mein 9 windows, aur kuch series mein test window nahi (per-series table mein "n/a"); asal nateeja pooled hoga. Ek window ka farq F1 bohat hila sakta hai.
- NAB benchmark data hai, live server se alag ho sakta hai; offline evaluation hai.
- Learning history: each round is reported on a different chunk, so changes are a trend, not proof. Gate and its threshold use the same chunk (the report chunk is separate). With only 1-3 windows per NAB series, many chunks have no real window.
- Uploaded data: labels are only as good as what the user provides; without labels only alert counts are available.

## Open items

- [ ] `Requirements.txt` -> `requirements.txt` rename confirm.
- [ ] GitHub push aur T05 PR merge confirm.
- [ ] README "Design decisions" section (T07 ke faislay) abhi likhna baqi.
- [ ] Git: abhi tak koi commit/push nahi hua (faisla: Module 1 mukammal hone par ek saath). `Requirements.txt` ka case-fix us waqt `git mv` se.
- [ ] T17 run poori karna, `chosen_config.yaml` ka hash note karna.
- [ ] `FINAL_TEST_DONE` guard aur `chosen_config.yaml` ki maujoodgi ka check `final_test.py` mein (T20).
- [ ] `final_test.py` mein check: `chosen_config.yaml` maujood ho aur `FINAL_TEST_DONE` na ho.

---

### GUIDE.md: done
- Aam insaan ke liye guide (structure, file locations, setup/run, dashboard use, pipeline flow, Table A, troubleshooting, glossary).

## Handoff notes for another AI

1. Pehle `MODULE1_BUILD.md` ke honesty rules aur section 9 (`CLAUDE.md` content) parhein.
2. Scope: sirf offline core, NAB dataset. Live mode, Prometheus, scheduler, Telegram, LLM, Autoencoder/LSTM abhi out of scope.
3. User ka style: Roman Urdu + English, practical step-by-step, complete ready-to-paste code, kam tokens (jab kehein to files na banayein, code chat mein dein).
4. Har task: tests saath likhein, `pytest` aur `ruff check .` chalayein, phir hi "done" kahein. Jo nahi hua wo saaf batayein.
5. Test set sirf T20 ke `final_test.py --final` mein, ek baar.

---

### Documentation handoff update: 2026-11-08
- `MDs/Project Blueprint.md` created as the master repo overview for future AI agents.
- This file explains the purpose, folder layout, source modules, test suite, experiment lifecycle, and the expected handoff workflow.
- Any future agent working in this repo should append findings to `PROGRESS.md`, `ISSUES.md`, and this blueprint when significant work is done.
