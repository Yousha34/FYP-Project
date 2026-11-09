# ISSUES.md

Khule masle aur unke fixes. `PROGRESS.md` build diary hai; yeh file sirf bugs ke liye hai.

**Rule:** naya masla **Issues** mein append karo. Jab fix ho jaye (tests pass), woh entry **Issues se hata kar** **Solutions** mein poori likho: problem, wajah, fix, test. Do jagah copy mat chhodo.

---

## Issues

_Abhi koi khula masla nahi._

---

## Solutions

### 2026-11-08 — `min_periods 2 must be ≤ window 1`

**Problem.** Final aur Learning (aur Explore, agar wahi series choose ho) crash: pandas `ValueError: min_periods 2 must be ≤ window 1`. 5-minute NAB series par nahi aata. Hourly series par aata hai (`realAdExchange`, kuch `realKnownCause`).

**Cause.** Feature windows time mein hain (`1h`, `1D`) aur series ke step se steps bante hain. Rolling std ko kam az kam 2 points chahiye. 5-minute data par `1h` = 12 steps. 1-hour data par `1h` = 1 step, aur `min_periods` 2 reh jata hai. Pandas window 1 par min_periods 2 reject karta hai. `build_features` har model se pehle chalta hai, is liye iforest/lof/ocsvm bhi isi par girte hain.

**Fix.** Jo window is step par 2 samples se chhoti ho, woh rolling block skip hota hai (`src/features/build.py`, `usable_window_steps`). Column us series par banta hi nahi. Hourly par `1h` skip, `1d` (24 steps) rehta hai. Daily par `1h` aur `1d` dono skip; `value`, lags, aur time features rehte hain. 5-minute data par kuch skip nahi hota, purane numbers same rehte hain. Skip ki list `attrs['skipped_windows']` mein hai.

Z-score ka default window `1D` hourly par 24 steps hai, woh yeh error nahi deta. Daily data par `1D` bhi 1 sample hai; wahan window 2 samples par widen hoti hai aur warning log hoti hai (`src/models/zscore.py`), taake tune beech mein na mare. Integer window jo pehle se 2 se chhoti ho, woh ab bhi `ValueError` hai.

**Limit.** Hourly series par 1-hour rolling mean/std nahi banta, kyunki ek ghante mein ek hi point hai. Model baqi features par chalta hai.

**Tests.** `tests/test_features.py::test_coarse_step_skips_windows_shorter_than_two_samples`, `tests/test_timeutil.py::test_zscore_coarse_step_uses_two_samples`. 5-minute column test aur NAB regression test isi change ke baad bhi pass hone chahiye.

---

### Documentation note: 2026-11-08
- Added the master handoff file `MDs/Project Blueprint.md` so future agents can understand the repo structure from zero to one hundred percent.
- This file complements `PROGRESS.md` and `ISSUES.md` and should be updated alongside implementation work.
