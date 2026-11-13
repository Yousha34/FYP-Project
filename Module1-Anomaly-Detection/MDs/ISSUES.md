# ISSUES.md

Khule masle aur unke fixes. `PROGRESS.md` build diary hai; yeh file sirf bugs ke liye hai.

**Rule:** naya masla **Issues** mein append karo. Jab fix ho jaye (tests pass), woh entry **Issues se hata kar** **Solutions** mein poori likho: problem, wajah, fix, test. Do jagah copy mat chhodo.

## Issues

### 2026-11-09: alert rules interval-aware nahi (CONFIRMED, khula)
Problem: k/n steps mein, cooldown 15 min, severity 5/15 min. Hourly par cooldown beasar (8 mein se 8 alerts), severity Low ke baad foran High.
Pin: test_cooldown_has_no_effect_on_hourly_data, test_severity_jumps_to_high_after_one_hourly_step.
Fix: strategy ke alert policy mein rakhna (implementation.md P1-T2/P2-T1) ya alag task.
Asar abhi: mehdood. Strategies (Predictions page) sirf 5-minute series par chalti hain, to is masle se wo mehfooz hain.

### 2026-11-09: off-grid timestamps drop hote hain, snap nahi (khula)
Problem: regularize off-grid rows drop karta hai. Kuch NAB series (realTraffic) ki 74-88% rows is se ud jati hain, baaqi NaN gap. Nayi/upload series jis ke timestamps jitter karein, un par system taba ho jata hai.
Asar: NAB-10 par 1-1 row (nateeje safe). P1-T1 ke selection run mein shamil thin (logging suppress hone ki wajah se dikha nahi).
Fix (baad mein): opt-in snap_tolerance in regularize (default off, NAB-10 numbers wahi). Abhi: P1-T1 mein >5% off-grid wali series eligible nahi.

## Known limitations (bug nahi, hadd)

- **No learnable strategy is proven better than the baseline.** zscore has no training step, so
  it cannot learn from feedback. iforest is "not supported" on the held-out series. The
  feedback and promotion route exists and is tested, but it cannot claim that the system
  improves.
- **The holdout is used up.** The 13 held-out series (split_v2) were evaluated once. Any redesign
  needs a new holdout (candidates: the 17 series excluded for a non-5-minute interval,
  off-grid timestamps or too few rows).
- **Strategies run only on 5-minute series with at least 2000 rows and at most 5% off-grid
  timestamps.** Alert rules are not interval-aware yet and off-grid timestamps are dropped, not
  snapped (see the two open issues above).
- **A prediction covers only the last 55% of a series** (first 30% fit, next 15% threshold).
- **The "alerts per day" warning level (20) is untuned.** It is a hint, not a measured limit.
- **A feedback learning run is fresh, not incremental.** It trains on the admitted series from
  scratch with its own gate. Its versions are not automatically turned into a new Strategy.
- **Older learning runs have no artifact hashes.** They are shown as historical and cannot be
  promoted or rolled back.
- **Few real windows make metrics noisy.** One window moves recall a lot. The page warns when
  there are fewer than 10.
- **Labels train nothing in the detector.** They only remove known anomaly rows from training
  data and are used for gates and evaluation. The detector fit stays unsupervised.

## Solutions

### 2026-11-08 — `min_periods 2 must be ≤ window 1`

**Problem.** Final aur Learning (aur Explore, agar wahi series choose ho) crash: pandas `ValueError: min_periods 2 must be ≤ window 1`. 5-minute NAB series par nahi aata. Hourly series par aata hai (`realAdExchange`, kuch `realKnownCause`).

**Cause.** Feature windows time mein hain (`1h`, `1D`) aur series ke step se steps bante hain. Rolling std ko kam az kam 2 points chahiye. 5-minute data par `1h` = 12 steps. 1-hour data par `1h` = 1 step, aur `min_periods` 2 reh jata hai. Pandas window 1 par min_periods 2 reject karta hai. `build_features` har model se pehle chalta hai, is liye iforest/lof/ocsvm bhi isi par girte hain.

**Fix.** Jo window is step par 2 samples se chhoti ho, woh rolling block skip hota hai (`src/features/build.py`, `usable_window_steps`). Column us series par banta hi nahi. Hourly par `1h` skip, `1d` (24 steps) rehta hai. Daily par `1h` aur `1d` dono skip; `value`, lags, aur time features rehte hain. 5-minute data par kuch skip nahi hota, purane numbers same rehte hain. Skip ki list `attrs['skipped_windows']` mein hai.

Z-score ka default window `1D` hourly par 24 steps hai, woh yeh error nahi deta. Daily data par `1D` bhi 1 sample hai; wahan window 2 samples par widen hoti hai aur warning log hoti hai (`src/models/zscore.py`), taake tune beech mein na mare. Integer window jo pehle se 2 se chhoti ho, woh ab bhi `ValueError` hai.

**Limit.** Hourly series par 1-hour rolling mean/std nahi banta, kyunki ek ghante mein ek hi point hai. Model baqi features par chalta hai.

**Tests.** `tests/test_features.py::test_coarse_step_skips_windows_shorter_than_two_samples`, `tests/test_timeutil.py::test_zscore_coarse_step_uses_two_samples`. 9 Nov 2026 ko poori suite chali: 162 passed, ruff clean (NAB regression test aur 5-minute column test samet). Hourly end-to-end ka test: `tests/test_p0_characterization.py::test_hourly_series_runs_end_to_end`.

### 2026-11-09: boundary windows ke alerts false alarm ginte the; windows_in_part khali part par IndexError

**Problem.** (1) split ki hadd par kati hui window `windows_in_part` se hat jati thi, lekin us ke andar ke alerts `evaluate_events` mein false alarm ginte the. Learning ke gate/report mein asli raasta tha: eval_on_chunk -> windows_in_part -> evaluate_events, chunk 80% ka 1/5 hai. (2) `windows_in_part` khali part par `part.index[0]` se IndexError.

**Cause.** Windows hat gayin, lekin un ke alerts evaluation ke andar reh gaye.

**Fix.** `split.split_windows` (inside, boundary; khali part -> ([], [])), `events.drop_alerts_in_windows`. run_one aur eval_on_chunk boundary windows ke alerts nikal dete hain; run_one result mein `alerts_excluded`. `windows_in_part` ka signature wahi.

**Asar.** NAB-10 par boundary = 0, frozen `nab10_v1` ke numbers nahi badalte. Learning aur nayi series par boundary windows wale case ab sahi hain.

**Tests.** tests/test_boundary_alerts.py (6 tests). tests/test_p0_characterization.py ka purana boundary test hata diya, kyunke wo purana (galat) behaviour pin karta tha.