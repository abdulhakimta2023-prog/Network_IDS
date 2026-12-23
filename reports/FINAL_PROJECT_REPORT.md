# Intelligent Network Intrusion Detection System Using Support Vector Machines (CIC-IDS2017)

**Final Academic & Engineering Project Report**
**Dataset:** CIC-IDS2017 (Canadian Institute for Cybersecurity)
**Date:** December 23, 2026
**Project Root:** `Network_IDS/`

---

## Executive Summary
This project designs, audits, validates, freezes, and deploys an **Intelligent Network Intrusion Detection System (IDS)** combining:
1. **Supervised Support Vector Machine (SVM) classification** (`Linear-kernel SVC`, `LinearSVC`, `Polynomial SVC`, `RBF SVC`),
2. **Independent unsupervised anomaly detection** (`One-Class SVM`, trained strictly on benign traffic without supervised feature selection),
3. **A FastAPI backend + self-contained offline 6-tab SOC monitoring dashboard** with SQLite alert persistence and batch CSV scanning,
4. **An authorized real-time network monitoring subsystem (Step 4B)** using Npcap 1.90 + Scapy 2.8.0 (header metadata only, no payload retention), bidirectional TCP/UDP flow aggregation, CICFlowMeter-compatible 69-feature extraction, bounded queue with drop counters, JSON-safe zero-duration handling, and the frozen Step 20K pipelines, and
5. **An optional local Ollama `qwen3:8b` AI Security Analyst** providing structured 4-section advisory triage explanations without modifying SVM predictions or thresholds.

A rigorous methodology audit drove three major discoveries:
- **Numerical stabilization (Step 20J):** Raw-feature signed `log1p` followed by `internal_train`-only median/IQR scaling eliminated extreme heavy-tail overflow (`max |score|` fell from **`3.18 × 10¹⁵` → `83.59`**) and lifted plain Linear SGD from **F1 `0.3986` → `0.9632`** (**AP `0.6761` → `0.9886`**, **ROC-AUC `0.7678` → `0.9980`**).
- **Feature selection vs. kernel complexity (Steps 20K-D / D2):** Under strictly fold-isolated `StratifiedGroupKFold` CV (`group_overlap = 0`), keeping all features (`k='all'`) improved AP by **~0.08–0.09** across every kernel and made `LinearSVC` (`0.9966`), `Polynomial SVC` (`0.9955`), `Linear-kernel SVC` (`0.9955`), and `RBF SVC` (`0.9947`) virtually indistinguishable — proving feature retention mattered far more than nonlinear kernel complexity.
- **Honest cross-day generalization (Step 20K-I):** Evaluated strictly once on the untouched Friday test set (`703,245` flows) using SHA-256–verified frozen models and Thursday-calibrated `2.0%` FPR thresholds, **`primary_linear_kernel_svc`** achieved **`F1 = 0.5472`**, **`Precision = 92.15%`**, **`Recall = 38.91%`**, **`FPR = 2.31%`**, and **`85.33%` `DDoS` recall** — while transparently exposing major blind spots on **`PortScan` (`2.00%`)** and **`Bot` (`0.00%`)**.

---

## 1. Objectives Mapping

| # | Project Objective | Implementation & Evidence |
| :--- | :--- | :--- |
| 1 | Analyze network traffic patterns & malicious activities | CIC-IDS2017 cleaning, duplicate audit, collection-day & label distributions (`data/manifests/cicids2017/`, `reports/figures/attack_distribution.png`) |
| 2 | Develop an SVM-based classification model | Raw baseline, Step 20J stabilized Linear SGD, Step 20K `LinearSVC` & `Linear-kernel SVC` |
| 3 | Compare Linear, Polynomial, and RBF kernels | Step 20K-D2 fair grouped-CV comparison (`k=30` & `k='all'`) in `experiments/step20k_kernel_fair/kernel_fair_comparison.csv` |
| 4 | Optimize performance using `GridSearchCV` | Fold-isolated `Pipeline` + `GridSearchCV` (`StratifiedGroupKFold`, 3 folds, `scoring='average_precision'`) |
| 5 | Implement One-Class SVM for anomaly detection | Step 20K-E independent benign-only `OneClassSVM(kernel='rbf', nu=0.01, gamma=0.01)` with zero supervised feature selection |
| 6 | Evaluate using precision, recall, F1 & confusion matrix | Reported across internal CV, Thursday external validation (`438,802` rows), and untouched Friday final test (`703,245` rows) |
| 7 | Develop interactive monitoring dashboard | Self-contained 6-tab SOC dashboard (`frontend/`) with Step 4B **Live Monitor**, backed by FastAPI (`backend/`), SQLite alerts & local Qwen3:8B analyst |

---

## 2. Dataset & Leakage-Free Partitioning
- **Dataset:** CIC-IDS2017 (`2,830,743` processed rows; `37,047` duplicate-overlap benign rows excluded).
- **Duplicate-aware frozen splits (`data/processed/cicids2017/splits/`):**
  - `internal_train` (`1,403,902` rows): `BENIGN` (`1,177,371`), `FTP-Patator`, `SSH-Patator`, `DoS slowloris`, `DoS Slowhttptest`, `DoS Hulk`, `DoS GoldenEye`, `Heartbleed`.
  - `internal_validation` (`247,747` rows): same attack families, duplicate-group disjoint.
  - **Thursday external validation** (`validation.csv`, `438,802` rows): `BENIGN` (`436,586`), `Web Attack – Brute Force` (`1,507`), `Web Attack – XSS` (`652`), `Infiltration` (`36`), `Web Attack – Sql Injection` (`21`) — **0.505%** attack prevalence.
  - **Friday final test** (`test.csv`, `703,245` rows): `BENIGN` (`414,322`), `PortScan` (`158,930`), `DDoS` (`128,027`), `Bot` (`1,966`) — **41.084%** attack prevalence.

### Methodology Audit Safeguards
An internal audit of the initial `train_svm_suite.py` identified (a) in-CV `StandardScaler`/`SelectKBest` fitting outside `Pipeline`, (b) reusing supervised `SelectKBest` for `OneClassSVM`, and (c) double-scaling risk if transforming already-scaled matrices. All three were corrected in **Step 20J** and **Step 20K**:
- Signed `log1p` applied directly to **raw unscaled features** (`x' = sign(x) * log(1 + |x|)`).
- Every CV fold fits `SimpleImputer → signed_log1p → RobustScaler → VarianceThreshold → (SelectKBest) → SVM` independently using `StratifiedGroupKFold` (`row_hash` groups, `group_overlap = 0`).
- `OneClassSVM` uses a strictly separate benign-only pipeline with **no supervised feature selection**.
- Thursday validation was used solely for external benchmarking and threshold calibration; Friday test was reserved strictly for a single hash-verified final run.

---

## 3. Experimental Progression & Results

### 3.1 Step 20J — Preprocessing Stabilization (`internal_validation`, `n = 247,747`)
| Metric | Baseline (RobustScaler only) | Step 20J (Raw Signed `log1p` + Robust) |
| :--- | ---: | ---: |
| Average Precision (AP) | `0.676132` | **`0.988574`** |
| ROC-AUC | `0.767792` | **`0.997989`** |
| Precision | `0.269087` | **`0.932313`** |
| Recall | `0.768436` | **`0.996098`** |
| F1-Score | `0.398596` | **`0.963150`** |
| `TN / FP` | `124,330 / 83,441` | **`204,880 / 2,891`** (−96.5% FP) |
| `FN / TP` | `9,257 / 30,719` | **`156 / 39,820`** (−98.3% FN) |
| `score_abs_max` | `3.18 × 10¹⁵` | **`83.59`** |
| `coef_l2_norm` | `68,361,144` | **`22.71`** |

### 3.2 Steps 20K-D, 20K-D2 & 20K-E1 — Grouped CV (`14,300` rows, `13,829` groups, `69` features)
| Experiment | Model | Best Parameters | Mean Grouped CV AP |
| :--- | :--- | :--- | ---: |
| 20K-D | `LinearSVC` | `C=5.0, k='all'` | **`0.996602`** |
| 20K-D2 | `Polynomial SVC` | `C=5.0, degree=3, coef0=1.0, gamma='scale', k='all'` | **`0.995507`** |
| 20K-D2 | `Linear-kernel SVC` | `C=5.0, k='all'` | **`0.995497`** |
| 20K-D2 | `RBF SVC` | `C=5.0, gamma=0.01, k='all'` | **`0.994667`** |
| 20K-D | `LinearSVC` *(for comparison)* | `C=1.0, k=30` | `0.907016` |
| 20K-E1 | `One-Class SVM` *(benign-only)* | `nu=0.01, gamma=0.01` | **`0.703145 ± 0.012662`** |

### 3.3 Steps 20K-G & 20K-H — Thursday Calibration & SHA-256 Frozen Models
At the Thursday **2.0% benign FPR** operating point (`8,731` FP / `436,586` benign):
- **`primary_linear_kernel_svc`** (`threshold = -1.0183340074776415`, SHA-256: `6A4FB4DA66D2006761B3B8AD976F7D6A9AB6F3E552F32A5086C2E572AC985E2D`): Recall **`91.79%`** (`Brute Force`: `91.37%`, `SQLi`: `100.00%`, `XSS`: `97.55%`, `Infiltration`: `0.00%`), Precision `18.89%`, F1 `0.3134`, ROC-AUC `0.9579`, AP `0.1238`.
- **`secondary_linear_svm`** (`threshold = -0.7234323098512272`, SHA-256: `A000AFEDCBDEE52C5321AC4045DEE250998F1882A57B189CA795B06E887932C5`): Recall **`84.03%`** (`Brute Force`: `80.89%`, `SQLi`: `61.90%`, `XSS`: `96.63%`, `Infiltration`: `0.00%`), Precision `17.58%`, F1 `0.2907`, ROC-AUC `0.9667`, AP `0.1213`.
- **`independent_one_class_svm`** (`threshold = -0.17796164135934323`, `anomaly_score = -decision_function`, SHA-256: `306E4ED0D506957EAFAE27A15124224F4B321CD4AFC6953D933F73E5E4BB6E73`): Recall `5.10%` overall (**`Infiltration`: `66.67%`**, `24/36`), Precision `1.28%`, F1 `0.0204`, ROC-AUC `0.8276`, AP `0.0148`.

### 3.4 Step 20K-I — Single Final Evaluation on Untouched Friday Test (`n = 703,245`)
Verified metadata flags: `model_refit_on_friday: false`, `preprocessing_refit_on_friday: false`, `hyperparameter_tuning_on_friday: false`, `threshold_adjustment_on_friday: false`, `model_selection_using_friday: false`.

| Frozen Model | AP | ROC-AUC | Precision | Recall | F1 | FPR | `TN / FP / FN / TP` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`primary_linear_kernel_svc`** | `0.662126` | `0.587301` | `92.15%` | **`38.91%`** | **`0.5472`** | `2.31%` | `404,743 / 9,579 / 176,499 / 112,424` |
| `secondary_linear_svm` | **`0.665712`** | `0.598467` | **`92.41%`** | `37.62%` | `0.5347` | **`2.15%`** | `405,394 / 8,928 / 180,241 / 108,682` |
| `independent_one_class_svm` | `0.631600` | **`0.757700`** | `76.09%` | `37.15%` | `0.4992` | `8.14%` | `380,598 / 33,724 / 181,592 / 107,331` |

#### Friday Per-Family Recall
| Frozen Model | `DDoS` (`128,027`) | `PortScan` (`158,930`) | `Bot` (`1,966`) |
| :--- | ---: | ---: | ---: |
| `primary_linear_kernel_svc` | **`109,247` (`85.33%`)** | **`3,177` (`2.00%`)** | `0` (`0.00%`) |
| `secondary_linear_svm` | `105,695` (`82.56%`) | `2,987` (`1.88%`) | `0` (`0.00%`) |
| `independent_one_class_svm` | `106,909` (`83.51%`) | `379` (`0.24%`) | **`43` (`2.19%`)** |

---

## 4. Application Architecture & Verification
- **Backend (`backend/app/`)**:
  - `inference.py`: serves **both** the SHA-256–verified 69-feature frozen Step 20K branch (`POST /api/frozen/predict`, `GET /api/frozen/status`) and the historical 67-feature suite (`POST /api/predict`, `/api/predict/batch`, `/api/simulate`). SQLite (`backend/alerts.db`) persists detected alerts and scan totals.
  - `ai_security_analyst.py`: connects to local **Ollama `qwen3:8b`** (`http://127.0.0.1:11434`, `num_gpu: 0`, `think: false`, `num_predict: 1024`, `timeout: 240s`). Strictly allowlists prediction fields, treats JSON values as untrusted evidence, returns `done_reason`, `eval_count`, and `truncated`, and guarantees `prediction_modified: false` and `thresholds_modified: false`.
- **Frontend (`frontend/`)**:
  - Self-contained offline dark-mode SOC dashboard (`index.html`, `styles.css`, `app.js`) with 6 tabs: Security Overview, SVM Kernel Comparison, One-Class Anomaly, Live Traffic Inspector (including the **Analyze with Qwen AI Analyst** 4-section panel), Alerts & Threat Log, and **Live Monitor** (Step 4B-7).
- **Verification Summary (Pre-Step 4B & Step 4B):**
  - `.\venv\Scripts\python.exe -m pytest backend\tests\ -v`: **`37 passed, 1 skipped`** (`1` expected absent-Scapy skip since Scapy `2.8.0` is installed; covers `test_api.py` [10], `test_cic_feature_extractor.py` [7], `test_live_monitor.py` [9], and `test_offline_replay.py` [11 passed, 1 skipped]).
  - Step 21G-5K & 5M: independently reconstructed exact 69-feature records from `validation.csv` rows `68,728` (`validation_037`) and `80,752` (`validation_038`), both `Infiltration` (labels omitted from requests) — both linear SVMs predicted `BENIGN`, while One-Class SVM flagged `ANOMALY` (`severity: MEDIUM`).
  - Step 3K live HTTP end-to-end verification (`:8000`): `validation_037` → `POST /api/frozen/predict` (`HTTP 200`, `BENIGN`/`ANOMALY`/`MEDIUM`) → `POST /api/ai/analyze` (`HTTP 200`, `95.367s`, `707` tokens, `done_reason: stop`, `truncated: false`, all 4 sections complete, `prediction_modified: false`, `thresholds_modified: false`, 3/3 frozen hashes matched).

---

## 5. Real-Time Network Monitoring (Step 4B)

### 5.1 Architecture & Data Flow
Live monitoring is built as an isolated, metadata-only subsystem that reuses the already-loaded `IDSService` singleton and frozen Step 20K pipelines without retraining or altering existing endpoints:

```text
Authorized NIC (Wi-Fi) -> Npcap 1.90 + Scapy 2.8.0 AsyncSniffer(store=False)
  -> _packet_to_observation() [header metadata only; raw Scapy packet & payload discarded immediately]
  -> Bounded queue.Queue(maxsize=2048) [non-blocking put_nowait(); explicit drop counter]
  -> FlowBuilder [bidirectional TCP/UDP over IPv4/IPv6; inactive expiry & graceful stop flush]
  -> CICFeatureExtractor [exact 69 raw CIC-IDS2017 features; NaN on zero-duration rates]
  -> IDSService.predict_frozen_single(..., log_alert=log_alerts) [default false]
  -> Deque (max 200 newest-first flow records) -> GET /api/live/results (_sanitize_json)
  -> Live Monitor dashboard tab (2 s active-tab polling; undefined rates rendered as '—')
```

Key modules:
- `backend/app/services/flow_builder.py`: `PacketObservation` (zero payload field), `FlowPacket`, `FlowRecord`, `FlowBuilder`.
- `backend/app/services/cic_feature_extractor.py`: exact 69-feature contract (preserving `Fwd URG Flags` and `CWE Flag Count`) implementing empirically verified CICFlowMeter semantics: L4-only transport header lengths (`TCP dataofs * 4` / fallback `20`, `UDP = 8`), payload-only packet length statistics, `Average Packet Size` first-packet duplication quirk (`sum(flowLengthStats)/total_pkts`), `ddof=1` sample std/variance, `floor(bwd/fwd)` `Down/Up Ratio`, `-1` TCP window sentinel, `5,000,000 µs` Active/Idle split, and `NaN` for zero-duration flow rates.
- `backend/app/services/offline_replay.py`: `OfflineReplayRunner` supporting observation streams and `.pcap`/`.pcapng` replay (`log_alert=False` enforced).
- `backend/app/services/live_monitor.py`: `LiveMonitor` capture lifecycle, `is_process_admin()` (`ctypes.windll.shell32.IsUserAnAdmin()`), `list_capture_interfaces()` (calls `import scapy.all` first to register the Windows/Npcap provider), bounded queue, worker thread, and graceful drain/flush on stop.
- `backend/app/routes/live.py`: isolated `/api/live/{interfaces,status,start,stop,results}` router with defensive recursive `_sanitize_json()`.

### 5.2 Capture Configuration & Administrator Requirements
- **Npcap 1.90:** installed with *WinPcap API-compatible Mode* unchecked, *Support raw 802.11 traffic* unchecked, and *Restrict Npcap driver access to Administrators only* checked (`sc.exe query npcap`: `STATE: 4 RUNNING`).
- **Scapy 2.8.0:** Installed in the project virtual environment. On Windows, registering the Scapy packet-capture provider is necessary for reliable interface discovery. After registration, the application successfully enumerates available network interfaces.
- **Elevation requirement:** Non-elevated IDE terminals (such as Antigravity IDE's integrated PowerShell) cannot capture packets or bypass Windows UAC. Operators must launch Uvicorn on port `8010` from a separate **Administrator: Windows PowerShell** window (`Win + R` → `powershell` → `Ctrl + Shift + Enter`).
- **Default safety settings:** capture never auto-starts on FastAPI boot; `bpf_filter` defaults to `"ip or ip6"`; `idle_timeout_seconds` accepts `1–600` (default `120`); `payload_retained` is always `false`; `log_alerts` defaults to `false`.

### 5.3 `ATTACK` vs. `ANOMALY` Semantics & Live Flow Results
Each completed flow is scored simultaneously by all three frozen pipelines (`true_label` is always `null` on live traffic):
- **`ATTACK` / `BENIGN`**: supervised linear SVM decision (`primary_linear_kernel_svc` at `t = -1.018334`, or optional `secondary_linear_svm` at `t = -0.723432`).
- **`ANOMALY` / `NORMAL`**: independent benign-only `OneClassSVM` (`anomaly_score = -decision_function`, `t = -0.177962`).
- **Combined severity**: `CRITICAL`, `HIGH`, `MEDIUM`, or `LOW` (`compute_severity()`). Because the two branches are independent, `ATTACK` and `ANOMALY` counts **may overlap** and represent **model predictions**, not confirmed intrusions.

| Verification Run | Captured (Enq / Unsup) | Flows | Predictions (Model Outputs) | Drops / OOO / Errors | Queue / Active | Actual Elapsed | `alerts.db` (`alerts / scan_stats`) |
| :--- | :--- | ---: | :--- | :--- | :--- | ---: | :--- |
| Step 4B-5D synthetic PCAP | `6` (`6 / 0`) | `2` | TCP: primary `BENIGN`, secondary `ATTACK`, OC `NORMAL`; UDP: all `BENIGN`/`NORMAL` | `0 / 0 / 0` | `0 / 0` | Offline | Unchanged (`15 / 15`) |
| Step 4B-6C `Wi-Fi` smoke test | `1,710` (`1,706 / 4`) | `240` | `30 ATTACK`, `30 ANOMALY` | `0 / 0 / 0` | `0 / 0` | `69 s` (`08:24:46–08:25:55`) | Unchanged (`29 / 123`) |
| Step 4B-7A/B elevated dashboard capture | `2,049` (`2,037 / 12`) | `110` | `38 ATTACK`, `78 ANOMALY` (`95` unique flagged: `21` both, `17` attack-only, `57` anomaly-only, `15` neither) | `0 / 0 / 0` | `0 / 0` | `86 s` (`08:40:16–08:41:42`) | Unchanged by capture (`29 / 127`*) |

*\*The `+4` `scan_stats` rows between 4B-6C and 4B-7A/B came from two `pytest backend\tests\` runs executing pre-existing `test_api.py` tests (`pytest`, `pytest_frozen`). Live captures wrote `0` rows to `alerts` or `scan_stats`.*

Note on Step 4B-6C timing: the planned smoke-test wait was `15 s`, while the actual recorded API window (`started_at` to `stopped_at`) was `~69 s`; the API timestamps are documented as the authoritative duration. Note on Step 4B-7A: active flows are finalized on inactivity timeout or graceful stop flush, which explains `0` processed flows mid-capture before stop.

### 5.4 JSON-Safe Zero-Duration Flow Handling (Step 4B-7)
Testing `/api/live/results` exposed an HTTP `500` error on zero-duration flows: `float(features.get("Flow Bytes/s", 0.0) or 0.0)` leaked Python `NaN` (since `bool(nan)` is `True`) into FastAPI JSON serialization.

Fix applied across three layers (preserving `.step4b7.bak` backups):
1. **Model input unchanged:** `features_dict_to_frozen_array()` keeps `NaN` so the frozen pipelines' `SimpleImputer` runs identically to training.
2. **Output & SQLite safety (`backend/app/services/inference.py`):** `_finite_float_or_none()` converts `None`/`NaN`/`±Inf` to `None` (`null` in JSON) in `predict_frozen_single()` metadata fields and stores SQL `NULL` in nullable `AlertStore.add_alert()` columns (`dst_port`, `flow_duration`, `flow_bytes_s`, `flow_packets_s`).
3. **Route & UI safety (`backend/app/routes/live.py`, `frontend/app.js`):** recursive `_sanitize_json()` guards `/api/live/results` responses; `liveFmtRate()` displays **`—`** (never `0`, `null`, `NaN`, or `Infinity`). In the Step 4B-7A/B capture, all `12 / 110` zero-duration flows (including `live_00000108` and `live_00000097`) returned `flow_bytes_s: null` and `flow_packets_s: null` under strict RFC-8259 JSON parsing (`parse_constant` rejecting `NaN`/`±Inf`).

Three regression tests were added in `backend/tests/test_live_monitor.py` covering `log_alerts=False`, `log_alerts=True` (isolated temporary SQLite DB verifying SQL `NULL` storage), `NaN` preservation for `SimpleImputer`, and raw non-finite in-memory records.

### 5.5 Live Monitor API Endpoints & Dashboard Controls
- **Endpoints:** `GET /api/live/interfaces`, `GET /api/live/status`, `POST /api/live/start`, `POST /api/live/stop`, `GET /api/live/results` (`limit=1..200`, `only_flagged=false`).
- **UI tab (`#tab-live`):** 6th isolated tab (`Live Monitor`) with privilege/privacy pills, `Wi-Fi`-prioritized interface selector (`autocomplete="off"`), frozen model picker (`primary_linear_kernel_svc` / `secondary_linear_svm`), `idle_timeout_seconds`, `bpf_filter`, `log_alerts` checkbox (unchecked by default, `autocomplete="off"`), `window.confirm()` guards on Start/Stop/alert-logging, visibly dimmed `.btn:disabled` buttons, KPI cards & session strip, `All Flows` / `Flagged Only` filter (`25–200` rows), disconnected/error banners, and **2-second non-overlapping polling only while the tab is active** (paused on tab switch, hidden tab, or `pagehide`).
- **Verification note:** `node --check frontend\app.js` passed, all 20 DOM IDs and 6 tabs passed verification, and a Node check of `liveFmtRate()` exited `0` (an earlier inline `node -e` call exited `1` solely due to PowerShell 5.1 stripping double quotes; re-run via here-string passed cleanly).
- **Pending browser visual checks:** the captured Chrome screenshot verified `STOPPED`, `Admin Ready`, `Payload Retention: OFF`, `Alert Logging: OFF`, `Wi-Fi` selected, `log_alerts` unchecked, dimmed `Stop Capture`, `2,049 / 110 / 38 / 78 / 0 / 0 / 0`, `Elapsed: 86 s`, and live IPv6/IPv4 rows (`live_00000110`, `live_00000109`). Visually confirming `live_00000108` (`—` in both rate columns, below the scroll fold) and switching to `Flagged Only` remain recorded as pending.
- **Integrity audit:** All 3 frozen model SHA-256 hashes, thresholds, Friday test outputs, `ai_security_analyst.py` (`9557BC79…51D1`), `flow_builder.py`, `cic_feature_extractor.py`, `live_monitor.py`, and all `.step3i.bak`/`.step4b7.bak`/`.step4b8.bak` backups remain preserved.

---

## 6. Honest Limitations, Caveats & Future Work
1. **Model selection after test:** `secondary_linear_svm` achieved slightly higher Friday AP (`0.6657` vs `0.6621`), ROC-AUC (`0.5985` vs `0.5873`), and slightly lower FPR (`2.15%` vs `2.31%`). Per research discipline, the frozen primary selection (`primary_linear_kernel_svc`) was **not** changed post-test.
2. **Held-out DDoS vs. truly unseen attacks:** Training included other DoS attacks (`DoS Hulk`, `GoldenEye`, `slowloris`, `Slowhttptest`). High `DDoS` recall (`82.6%–85.3%`) represents generalization to a held-out DDoS scenario, not universal zero-day detection.
3. **`PortScan` & `Bot` blind spots:** Account for ~87%–89% of all missed Friday attacks across every model. Future work should investigate flow-aggregation/windowed features, protocol-specific features, or multiclass/ensemble architectures evaluated under the same strict cross-day protocol.
4. **Threshold transfer & FPR drift:** Thursday `2.00%` FPR was calibration-set performance. Supervised linear SVMs transferred closely (`2.15%` / `2.31%`), while `One-Class SVM` drifted 4× (`8.14%`).
5. **Prevalence effect on AP vs. ROC-AUC:** Friday's `41.08%` prevalence mechanically elevates AP relative to Thursday (`0.51%`); AP must not be compared directly across splits.
6. **Live traffic distribution shift:** Real `Wi-Fi` captures flagged ordinary-looking DNS, HTTPS, and background traffic as `ATTACK` or `ANOMALY`. Operational deployment would require separate host-baseline calibration, false-positive analysis, and validation without modifying frozen research artifacts.
7. **PCAP-to-CICFlowMeter parity:** Synthetic and L4 header/payload tests pass, but a direct numerical comparison against an authorized reference PCAP processed by upstream CICFlowMeter remains future work.
8. **Local AI Analyst (`qwen3:8b`) caveats:** During live verification, Qwen accurately converted microseconds to seconds (`5.005s`) and explained model disagreement, but occasionally (a) described raw byte/packet rates or durations as "typical"/"normal"/"low" without a supplied baseline, and (b) misattributed TCP/UDP port `444` (to `chargen`/`echo` instead of IANA `snpp`). AI explanations must remain **advisory triage guidance**, never authoritative ground truth.
9. **Planned follow-up improvements:**
   - Optional **"Send live flow to Qwen AI Analyst"** button (intentionally kept out of Step 4B-7 to preserve module isolation).
   - Null-safe `flow_bytes_s` display in the pre-existing **Alerts & Threat Log** tab (where `Math.round(null)` currently renders `0` if a zero-duration alert is logged).
   - Complete the two pending Chrome visual checks (`live_00000108` rate cells and `Flagged Only` filter) and throughput/latency stress testing under higher packet rates.

---

## 7. Generated Figures & Tables
- [thursday_vs_friday_metrics.png](figures/step20k/thursday_vs_friday_metrics.png)
- [per_family_recall_comparison.png](figures/step20k/per_family_recall_comparison.png)
- [missed_attacks_breakdown_friday.png](figures/step20k/missed_attacks_breakdown_friday.png)
- [step20j_preprocessing_impact.png](figures/step20k/step20j_preprocessing_impact.png)
- [thursday_vs_friday_delta.csv](step20k_final_tables/thursday_vs_friday_delta.csv)
- [friday_missed_attacks_breakdown.csv](step20k_final_tables/friday_missed_attacks_breakdown.csv)
- [step20k_final_scientific_report.md](step20k_final_scientific_report.md)
