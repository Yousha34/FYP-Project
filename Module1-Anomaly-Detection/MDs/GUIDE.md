# GUIDE.md: Server Anomaly Detection (Module 1), aam insaan ke liye

Ye guide un logon ke liye hai jo programmer nahi hain. Technical lafz English mein hain, samjhaana Roman Urdu mein.

---

## 0. Project ek nazar mein

**Masla:** Server ka CPU, network, disk wagaira har waqt badalte hain. "CPU 90% se upar to alert" jaisi fixed limit kabhi ghalat alarm deti hai aur kabhi asal masla miss kar deti hai.

**Hal:** Computer ko server ka "normal" behaviour seekhaya jata hai. Jo cheez normal se hat kar ho use **anomaly** (ajeeb cheez) kehte hain aur alert diya jata hai.

**Is project mein kya hai:**
- **Data:** NAB (Numenta Anomaly Benchmark), ek public dataset jis mein asli server metrics aur anomalies ki jagah (labels) likhi hoti hai. Aap apni CSV bhi upload kar sakte hain.
- **4 methods ka muqabla:** Z-score (sab se saada, baseline), Isolation Forest, LOF, One-Class SVM.
- **Dashboard:** sab kuch web page se hota hai: data dekhna, model chalana, prediction save karna, baad mein labels se evaluation, final test, aur "seekhna" (learning rounds).

**Ye "offline" hai:** sirf purane saved data par chalta hai. Live server ki monitoring is hisse mein nahi.

---

## 1. Dashboard kholna (sab se pehle ye karein)

```powershell
cd Module1-Anomaly-Detection
.\.venv\Scripts\Activate.ps1
streamlit run src/dashboard/app.py
```

Browser mein `http://localhost:8501` khulta hai. Left sidebar mein 7 pages hain:

| Page | Kaam |
| --- | --- |
| **Data** | Data chunna ya upload karna, poori series dekhna |
| **Explore** | Ek model chala kar uski anomalies aur asal anomalies ka muqabla |
| **Compare** | Chaaron models ka muqabla |
| **Predictions** | Saved, version-pinned strategy se label-blind prediction; baad mein alag evaluation |
| **Final** | Settings tune karna, freeze karna, test ek baar chalana |
| **Learning** | Rounds mein model ka "seekhna" |
| **Registry** | Jo kuch save hua uski list |

Pehle **Data** page par series chunein. Baqi pages usi series ko istemal karte hain.

---

## 2. Har page kaise istemal karna hai

### 2.1 Data page

**"Choose data" tab:**
1. Dataset `nab` chunein. Categories ka filter hai, aur "sirf wo series jin mein kam az kam 1 asal window ho" ka checkbox.
2. Series chunein (naam ke saath "(N windows)" likha hota hai).

**"Upload CSV" tab:** apni file daalein.
- Zaroori columns: `timestamp`, `value`. Kam az kam 1000 rows, max 50 MB.
- Labels **optional** hain: ya to CSV mein `label` column (0 ya 1), ya alag windows CSV (columns `start`, `end`).
- Agar file mein masla ho to saaf error likha aata hai. Sab theek ho to "Save dataset" dabayein, phir "Choose data" mein usay chunein.

**Page ka nateeja:**
- Upar **banner**: rows, interval (kitne minute ka data), asal windows, validation/test mein windows, gap rows, labels haan/nahi.
- **Graph:** poori series. Neela, peela, jamni background = train, validation, test. **Laal hisse = asal anomalies** (agar labels hon). Grey nishan = gaps (jahan data nahi tha, wahan score nahi hota).
- Parts ki table, asal windows ki list, aur data table (CSV download).

### 2.2 Explore page

Upar likha hota hai "EXPLORE mode: validation par; ye numbers samajhne ke liye hain, final nateeja nahi."

**Left sidebar (settings):**
- **Model:** zscore, iforest, lof, ocsvm.
- Model ka parameter (jaise iforest ke trees).
- **Threshold percentile:** kitna ajeeb hone par "flag" ho. Zyada number = kam alerts.
- **Persistence k / n:** "pichli n readings mein se k ajeeb hon tab alert". Ek akeli spike par alert nahi aata.
- **Cooldown:** ek alert ke baad itne minute tak wahi alert dobara nahi.

**Nateeja:**
- **Headline:** jaise "6 real windows: caught 3, missed 3; 5 false alarms".
- **Metrics:** precision (jitne alerts diye un mein sahi kitne), recall (asal masle kitne pakde), F1 (dono ka tawazun), false alarms/day, median delay.
- **Graph:** neeli line = value. **Hara hissa = asal window jo pakdi gayi.** **Laal hissa = asal window jo miss hui.** **Hara dot** = hamara alert jo asal window ke andar aaya. **Narangi x** = false alarm (asal window ke bahar).
- Neeche **score graph:** line dashed threshold se upar jaye to "ajeeb".
- **"Each real window: caught or missed" table**, **false alarms ki list**, **saare alerts**, aur CSV download.

**Labels na hon to:** sirf alerts dikhte hain (kitne, din mein kitne, kitni rows flag hui). Precision, recall ya F1 **nahi** dikhte, kyunke asal jawab maloom nahi.

### 2.3 Predictions page (pehle prediction, phir evaluation)

Yeh Explore/Final se alag workflow hai. Prediction banate waqt system label files nahi parhta.

1. **New prediction** tab mein series aur saved strategy chunein. Version exact pin hota hai.
2. Compatibility check 5-minute interval, kam az kam 2000 rows aur zyada se zyada 5% off-grid rows dekhta hai. Strategy status/evidence bhi parhein.
3. **Create prediction** dabayein. Pehle 30% par fit, aglay 15% par threshold calibration, aakhri 55% par score/alerts bante hain.
4. Prediction ID, input/strategy hashes, threshold, scored range, alerts aur scores save hote hain. Scores/alerts CSV download ho sakti hain.
5. Prediction save hone ke baad **Attach labels from this dataset** dabayein. Evaluation saved alerts ko labels se milati hai; model dobara nahi chalta aur purana prediction nahi badalta. Naye labels alag evaluation banate hain.
6. **History** tab mein pehle se saved predictions/evaluations dekhein.

Labels na hon to **Not validated** rehta hai; sirf detector output ke counts/rates dikhte hain. Labelled magar zero-window aur scored period mein koi window na hone ke cases alag hain. Na naapi gayi metric 0 nahi dikhayi jati.

**Zaroori had:** `adapt_zscore` baseline hai. `adapt_iforest` held-out data par supported nahi. Compatibility pass hona accuracy ki guarantee nahi. 20 alerts/day ka warning sirf untuned hint hai. Feedback decision/apply services maujood hain, lekin dashboard par feedback controls abhi nahi.

### 2.4 Compare page

1. Series chunein (ek ya kai, pooled).
2. Har model ka percentile aur alert rules set karein.
3. **"Run comparison"** dabayein (kai series par thora waqt lagta hai).

Nateeja: chaaron models ki pooled table, bar chart (caught, missed, false alarms), aur neeche har asal window ke liye har model ka status ("caught (+X min)" ya "MISSED"). Kam windows hon to nateeja noisy hota hai.

### 2.5 Final page (imtihan)

Yahan **test ek baar** chalta hai. Pehle settings tune hoti hain (validation par), phir freeze, phir test.

1. **Experiment banayein:** dataset aur labelled series chunein. Coverage table dikhati hai ke validation aur test mein kitni asal windows hain. Agar pooled validation ya test mein 0 hon to experiment banta hi nahi.
2. **Run tuning:** validation par grid chalta hai. Jitni baar chahein (freeze se pehle).
3. **Freeze:** settings file mein likhi jati hain aur uska **SHA256 hash** screen par dikhta hai. Is ke baad tuning band.
4. **Run final test:** ek checkbox "main samajhta hoon ye sirf ek baar hoga" ke baad. Chalne ke baad button ghayab ho jata hai.
5. **Table A:** pooled aur per-series nateeja, chart, CSV.

**Purana NAB-10 experiment (`nab10_v1`)** pehle se mukammal aur **locked** hai (command line se chala tha). Wo sirf dekha ja sakta hai, dobara nahi chalta.

**Kyun ek baar?** Agar aap test ke nateeje dekh kar settings badalte rahein to nateeja jhoota ho jata hai (imtihan ka paper dekh kar jawab tayyar karna).

### 2.6 Learning page

"Seekhna" ka matlab yahan: **zyada purane data par dobara train karna, aur naya model tabhi lagana jab wo kharab na ho.**

- Data ka **pehla 80%** (test part kabhi nahi chhoota) 5 waqt ke hisson (C1 se C5) mein baanta jata hai.
- **Round 1:** model C1 par seekhta hai, wo pehla "champion" banta hai.
- **Round 2:** naya model (challenger) C1+C2 par seekhta hai. Gate chunk C3 par dekha jata hai: challenger tabhi champion banta hai jab uska F1 kam na ho aur false alarms/day 10% se zyada na barhein. Phir C4 par report.
- **Round 3:** isi tarah C1 se C3 par, gate C4, report C5.
- Bina labels ke gate "UNVERIFIED" hota hai (sirf flagged rows ka hissa 0.1% se 3% ke andar ho).

**Nateeja:** headline, history graph (har round ka F1, recall, false alarms/day), round table (accept ya reject aur wajah), har series ka alag nateeja.

**Honest baat:** har round ka nateeja alag chunk par naapa jata hai (C3, C4, C5), is liye graph ka upar ya neeche jana "trend" hai, "saboot" nahi. Behtari ki koi guarantee nahi. Agar F1 na barhe to wohi nateeja hai.

### 2.7 Registry page

- Final-mode experiments ki list (state: created, tuned, frozen, final_done; locked ya nahi; config hash).
- Learning run ke model versions (v1, v2, v3), ACTIVE champion, aur har version ki tafseel.

---

## 3. Labels ke dono cases

| Cheez | Labels **hain** | Labels **nahi** |
| --- | --- | --- |
| Asal windows ka graph | Haan | Nahi |
| Precision, recall, F1 | Haan | **Nahi dikhte** |
| Har window caught/missed | Haan | Nahi |
| Threshold | Normal (window ke bahar) rows se | Saari validation rows se (thora unchi) |
| Final mode | Chalta hai | Nahi chalta (nateeja naapne ko kuch nahi) |
| Learning gate | F1 aur false alarms/day | Sirf flagged-rate band (UNVERIFIED) |

**"Labelled, lekin 0 anomalies"** aur **"unlabelled"** alag cheezein hain. NAB ki kuch series (jaise `artificialNoAnomaly`) labelled hain aur unmein koi anomaly nahi.

---

## 4. Project structure (folders)

```
Module1-Anomaly-Detection/
├── data/
│   ├── raw/NAB/             NAB ka data (alag se download, Git mein nahi)
│   └── uploads/             Aap ke upload kiye hue datasets (Git mein nahi)
├── notebooks/               Tajurbe aur data dekhne ki notebooks
├── src/                     ASAL CODE
│   ├── config.py            Features ki settings aur SEED
│   ├── timeutil.py          Waqt ke windows ko steps mein badalna
│   ├── datasets/            labels.py, registry.py, upload.py
│   ├── loaders/             nab_loader.py
│   ├── preprocessing/       clean.py, split.py
│   ├── features/            build.py
│   ├── models/              zscore, iforest, lof, ocsvm
│   ├── scoring/             threshold.py, alerts.py
│   ├── evaluation/          events.py (window table, metrics), summary.py
│   ├── pipeline.py          Sab kuch jodne wala run_one()
│   ├── experiments/         tuning/freeze/final aur held-out generalization
│   ├── learning/            rounds.py, registry.py, view.py
│   ├── predictions/         strategy, label-blind service, store, evaluation, feedback
│   └── dashboard/           app.py (router), views/ (7 pages), plots.py, common.py
├── tests/                   Khud-ba-khud check karne wale tests
├── experiments/
│   ├── results/, runs/      Saved/locked final experiment output
│   ├── generalization/      Frozen splits, selection, one-time holdout
│   ├── strategies/          Saved recipe versions
│   ├── predictions/        Prediction, evaluation, feedback records
│   └── learning/            Learning runs, versions, lineage
├── MDs/                     GUIDE, issues, progress, blueprint, vision, implementation
└── requirements.txt
```

**Usool:** saari logic `src/` mein hai; dashboard sirf dikhata hai aur button se functions chalata hai.

---

## 5. Kaun si cheez kahan hai

| Aap kya dhoondh rahe hain | Kahan |
| --- | --- |
| Data file parhna | `src/loaders/nab_loader.py` |
| Labels (point se window, windows CSV) | `src/datasets/labels.py` |
| Upload ke checks aur save | `src/datasets/upload.py` |
| NAB ki saari series ki list | `src/datasets/registry.py` |
| Safai aur train/val/test taqseem | `src/preprocessing/` |
| Features | `src/features/build.py` |
| Chaar models | `src/models/` |
| Threshold, alert, severity | `src/scoring/` |
| Precision/recall/F1, har window ka caught/missed | `src/evaluation/events.py` |
| Sab jodne wala function | `src/pipeline.py` |
| Tune/freeze/final test | `src/experiments/runs.py` |
| Learning rounds, champion/challenger | `src/learning/rounds.py` |
| Model versions | `src/learning/registry.py` |
| Strategy compatibility/evidence | `src/predictions/strategy.py` |
| Label-blind saved prediction | `src/predictions/service.py` |
| Saved prediction evaluation | `src/predictions/evaluation.py` |
| Feedback decision and learning handoff | `src/predictions/feedback.py`, `feedback_learning.py` |
| Dashboard pages | `src/dashboard/views/` |
| Purane NAB-10 ka final nateeja (Table A) | `experiments/results/TEST_20261028_215223/` |

---

## 6. Project mein kya ho raha hai (kahani)

Ek series (jaise ek server ka CPU) ke saath:

1. **Parhna:** timestamp, value, aur labels (agar hon).
2. **Safai:** data barabar waqfe par laya jata hai. Chhote gaps (3 steps tak) bhar diye jate hain, bade gaps "gap" mark hote hain (na normal, na anomaly).
3. **Taqseem:** waqt ke hisaab se 60% train, 20% validation, 20% test. Random shuffle kabhi nahi.
4. **Features:** pichle 1 ghante aur 1 din ka average/std/min/max, pichli values, farq, ghanta aur din. Sab sirf **pichle** data se.
5. **Seekhna (train):** model sirf train se "normal" seekhta hai (labels hon to anomaly rows hata di jati hain).
6. **Score:** har point ko ek number: kitna ajeeb hai.
7. **Threshold:** validation ke normal scores ka high percentile. Is se upar = flagged.
8. **Alert:** persistence (k of n), cooldown, severity (Low/Medium/High).
9. **Naapna:** asal window mein kam az kam ek alert aaye to "pakdi gayi". Is se precision, recall, F1, false alarms/day, delay.

**Honesty rules:**
- Jo naapa nahi gaya, wo kahin nahi likha jata.
- Test set har experiment ke liye ek baar.
- Agar simple z-score behtar nikle to wohi report hoga.
- Labels ke baghair accuracy ka koi number nahi.

---

## 7. Purane NAB-10 ka final nateeja (Table A, test, 9 windows)

| Model | Detected | Precision | Recall | F1 | False alarms/day |
| --- | --- | --- | --- | --- | --- |
| Z-score (baseline) | 5/9 | 0.20 | 0.56 | 0.29 | 1.03 |
| Isolation Forest | 8/9 | 0.87 | 0.89 | 0.88 | 0.47 |
| LOF | 6/9 | 0.64 | 0.67 | 0.65 | 4.68 |
| One-Class SVM | 8/9 | 0.66 | 0.89 | 0.76 | 7.07 |

Ye numbers 28 Oct 2026 ke ek test run se aaye hain (Final page par `nab10_v1` mein bhi dikhte hain). Learning ya naye experiments ka koi number is table mein nahi hai.

**Isay kaise parhein:**
- Sirf 9 test windows: ek window ka farq recall ko ~11 points hila deta hai. Ye ishara hai, pakka saboot nahi.
- Window-based precision unchi lag sakti hai jab ek window mein bohat alerts aayein; false alarms/day saath dekhein.
- Delay lambi hai kyunke NAB ki windows chaudi hain, ye model ki kamzori nahi.
- NAB ek benchmark hai, hamara live server nahi.
- OCSVM aur LOF ke false alarms/day zyada hain.

---

## 8. Command line (sirf zaroorat par)

| Kaam | Command |
| --- | --- |
| Dashboard | `streamlit run src/dashboard/app.py` |
| Tests | `pytest -q` |
| Style check | `ruff check .` |

Purani scripts (`python -m src.experiments.tune`, `run_all`, `final_test --final`) abhi bhi maujood hain, lekin NAB-10 ka experiment mukammal hai. **Unhein dobara na chalayein** (tuning se chosen_config.yaml badal jati, aur final test inkar karega). Naye experiments dashboard ke Final page se karein.

---

## 9. Aam masle aur hal

| Masla | Hal |
| --- | --- |
| `(.venv)` nahi dikhta | `.\.venv\Scripts\Activate.ps1` |
| "No module named src..." | Command project ke root folder se chalayein |
| Streamlit email maange | Enter dabayein |
| NAB data na mile | `git clone --depth 1 https://github.com/numenta/NAB data/raw/NAB` |
| Final page par Run ka button nahi | Experiment pehle hi locked ya final_done hai (normal) |
| Final mode mein "labels chahiye" | Is series mein labels nahi; labelled series chunein |
| Learning mein "no real windows in gate chunk" | NAB mein har series ki 1-3 windows hain; kai chunks mein koi window nahi hoti. Bug nahi, data ki limitation |
| Tuning ya learning mein parallel crash | Workers 1 rakhein |

---

## 10. Glossary

| Lafz | Matlab |
| --- | --- |
| Anomaly | Normal se hat kar ajeeb cheez |
| Baseline | Sab se saada tareeqa jis se baqi ka muqabla hota hai |
| Threshold | Wo hadd jis se upar score ho to "ajeeb" |
| Persistence | Lagataar kuch readings ajeeb hon tab alert |
| Cooldown | Ek alert ke baad kuch der wahi alert nahi |
| Window | Anomaly ka waqt ka hissa (NAB point nahi, hissa label karta hai) |
| Caught / Missed | Asal window mein hamara alert aaya / nahi aaya |
| False alarm | Alert jo kisi asal window ke andar nahi |
| Precision / Recall / F1 | Alerts ki durustgi / asal masle pakadna / dono ka tawazun |
| Validation / Test | Settings tune karne ka hissa / aakhri imtihan (ek baar) |
| Freeze | Settings ko lock karna taake test ke baad badli na ja sakein |
| Champion / Challenger | Maujooda model / naya model jo tabhi lagta hai jab behtar ya barabar ho |
| Pooled | Sab series ko mila kar ek nateeja (ginti jama karke) |
| Data leakage | Model ka future ka data dekh lena (jhoota acha nateeja) |
| Labelled / Unlabelled | Asal anomalies maloom hain / maloom nahi |

## 11. Prediction, evaluation and feedback: technical notes

**What a prediction is.** A prediction is saved before any label is looked at. It uses a
saved strategy recipe (detector, threshold percentile, alert rule, data layout) at an exact
version. The first 30% of a series is used to fit the model, the next 15% to set the threshold,
and only the last 55% is scored. This adapts a detector to that series; it is not a globally
transferred fitted model.

**Not validated by default.** A prediction has no accuracy. The page says "Not validated"
until labels are attached afterwards as a separate evaluation. If no labels exist, the
evaluation shows only counts of what the detector produced; precision, recall and F1 are never
shown as 0 when they were not measured.

**Labels afterwards.** "Attach labels" compares the SAVED alerts with the real anomaly windows.
Nothing is re-run. The record keeps the label source and a hash of the labels. New labels create
a new evaluation; old ones are never changed.

**Feedback.** The feedback decision and apply-to-learning path exist in Python services. An
explicit decision records actor, reason, label hash, strategy, and eligibility checks.
Unlabelled data, protected series (the NAB-10 final test and consumed holdout), or a changed
strategy cannot be accepted. An accepted decision starts a NEW learning run; it never edits
the old strategy. Feedback controls are not yet exposed in the Predictions page.

**Versions.** New learning versions record their parent, training chunks, feedback provenance,
and hashes of model files. Promotion requires passing evidence measured on chunks not used to
train that version. Rollback only moves the active pointer back to an earlier champion; nothing
is deleted and the active-history log is kept. Older versions without hashes remain historical
and cannot be promoted or rolled back.