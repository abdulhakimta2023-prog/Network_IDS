# Intelligent Network IDS — Final Delivery & Acceptance Checklist

**Project:** Intelligent Network Intrusion Detection System Using Support Vector Machines (`Network_IDS/`)
**Dataset:** CIC-IDS2017
**Date:** December 23, 2026
**Status:** Ready for Final Acceptance *(2 optional Chrome visual checks noted below)*

---

## 1. Project Overview & Architecture

The delivered system combines three isolated layers behind a single FastAPI backend and a self-contained offline 6-tab SOC dashboard:

1. **Research & Frozen Classification Layer (Step 20K):**
   - Supervised linear SVMs (`primary_linear_kernel_svc`, `secondary_linear_svm`) trained and selected under fold-isolated, duplicate-aware `StratifiedGroupKFold` (`group_overlap = 0`, 69 raw features).
   - Independent benign-only `One-Class SVM` anomaly detector with no supervised feature selection (`anomaly_score = -decision_function`).
   - All three models and their Thursday-calibrated `2.0%` FPR thresholds are SHA-256 verified at load time.
   - Historical 67-feature SVM suite (`raw_baseline_sgd`, `linear_svm_stabilized`, `linear_svc`, `poly_svc`, `rbf_svc`, `one_class_svm`) remains preserved on separate routes.
2. **Authorized Real-Time Network Monitoring Layer (Step 4B):**
   - Npcap `1.90` + Scapy `2.8.0` (`AsyncSniffer(store=False)`) extracting header metadata only (**no payload retention**).
   - Bounded queue (`max_queue_size=2048`) with explicit drop counter → bidirectional TCP/UDP `FlowBuilder` → `CICFeatureExtractor` (69 features, CICFlowMeter quirks verified) → frozen Step 20K `IDSService` singleton.
   - JSON-safe zero-duration handling: `NaN` preserved inside `features_dict_to_frozen_array()` for `SimpleImputer`, converted to JSON `null` in `/api/live/results`, SQL `NULL` if `log_alerts=true`, and rendered as `—` in the UI.
   - `log_alerts` defaults to **`false`**; capture never auto-starts on FastAPI boot.
3. **Optional Local AI Security Analyst (Step 3):**
   - Local Ollama `qwen3:8b` (`http://127.0.0.1:11434`, CPU mode `num_gpu: 0`, `think: false`, `num_predict: 1024`, `timeout: 240s`).
   - Strictly advisory: explains recorded prediction JSON in 4 sections without modifying predictions or thresholds (`prediction_modified: false`, `thresholds_modified: false`).

---

## 2. Dataset & Frozen Model Inventory

### Duplicate-Aware CIC-IDS2017 Splits (`data/processed/cicids2017/splits/`)
| Partition | Rows | Attack Prevalence | Attack Families |
| :--- | ---: | ---: | :--- |
| `internal_train` | `1,403,902` | `16.14%` | `FTP-Patator`, `SSH-Patator`, `DoS slowloris`, `DoS Slowhttptest`, `DoS Hulk`, `DoS GoldenEye`, `Heartbleed` |
| `internal_validation` | `247,747` | `16.14%` | Same families (duplicate-group disjoint) |
| External `validation.csv` (Thursday) | `438,802` | `0.505%` | `Web Attack – Brute Force` (`1,507`), `XSS` (`652`), `Infiltration` (`36`), `SQLi` (`21`) |
| Final `test.csv` (Friday, single-use) | `703,245` | `41.084%` | `PortScan` (`158,930`), `DDoS` (`128,027`), `Bot` (`1,966`) |

### SHA-256–Verified Frozen Models (`artifacts/models/step20k_frozen/`)
| Model Key | File | Threshold | SHA-256 | Friday F1 |
| :--- | :--- | ---: | :--- | ---: |
| `primary_linear_kernel_svc` | `primary_linear_kernel_svc.joblib` | `-1.0183340074776415` | `6A4FB4DA66D2006761B3B8AD976F7D6A9AB6F3E552F32A5086C2E572AC985E2D` | `0.5472` |
| `secondary_linear_svm` | `secondary_linear_svm.joblib` | `-0.7234323098512272` | `A000AFEDCBDEE52C5321AC4045DEE250998F1882A57B189CA795B06E887932C5` | `0.5347` |
| `independent_one_class_svm` | `independent_one_class_svm.joblib` | `-0.17796164135934323` | `306E4ED0D506957EAFAE27A15124224F4B321CD4AFC6953D933F73E5E4BB6E73` | `0.4992` |

Decision record: `experiments/step20k_threshold_analysis/frozen_model_selection_decision.json`
Authoritative 69-feature schema: `experiments/step20k_one_class_svm/one_class_svm_metadata.json` (`encoding="utf-8-sig"`).

---

## 3. Windows PowerShell 5.1 Installation & Startup

### A. Fresh Environment Setup
```powershell
cd D:\Network_IDS
python -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```
All **22** declared dependencies (including `scapy>=2.6,<3.0`) are verified against `the project's Python 3.11 virtual environment` (`Python 3.11.0`).

### B. Npcap Prerequisite (Live Capture Only)
Download and install **Npcap 1.90+** from `https://npcap.com/` as Administrator with:
- **WinPcap API-compatible Mode:** Unchecked
- **Support raw 802.11 traffic / monitor mode:** Unchecked
- **Restrict Npcap driver access to Administrators only:** Checked

### C. Standard Dashboard Startup (No Live Capture)
```powershell
cd D:\Network_IDS
.\venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8010
```
- Dashboard: `http://127.0.0.1:8010`
- OpenAPI docs: `http://127.0.0.1:8010/docs`

### D. Elevated Startup (Required for Live Packet Capture)
Non-elevated IDE integrated terminals cannot bypass Windows UAC. Open a separate elevated window via **`Win + R` → `powershell` → `Ctrl + Shift + Enter`**, approve UAC, and run:
```powershell
if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw "STOP: This window is NOT running as Administrator."
}
Get-NetTCPConnection -LocalPort 8010 -State Listen -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty OwningProcess -Unique |
    ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 1
cd D:\Network_IDS
.\venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8010
```

### E. Optional Local Qwen3:8B / Ollama Setup
No external API key is needed:
```powershell
ollama list
```
Confirm `qwen3:8b` is installed and Ollama is reachable on `http://127.0.0.1:11434`. If Ollama is stopped, the IDS continues working and `POST /api/ai/analyze` returns `HTTP 503`.

---

## 4. FastAPI & Dashboard Demonstration Steps

1. Open `http://127.0.0.1:8010` and press **`Ctrl + Shift + R`**.
2. Confirm top badge shows **`5 SVM Models Ready`**.
3. **Security Overview / SVM Kernel Comparison / One-Class Anomaly:** present Step 20J, grouped-CV kernel comparison (`k=30` vs `k='all'`), and One-Class SVM results.
4. **Live Traffic Inspector (Frozen SVM + Qwen3:8B):**
   - Confirm AI badge shows **`qwen3:8b Ready (CPU)`**.
   - Select **`Step 20K Frozen Primary (Linear-kernel SVC)`** and **`validation_037`**.
   - Click **Classify Connection** → `BENIGN` (primary & secondary), `ANOMALY` (One-Class SVM), `MEDIUM`.
   - Click **Analyze with Qwen AI Analyst** (~45–95 s on CPU) → review 4-section brief and `prediction_modified=false`, `thresholds_modified=false`, `truncated=false`.
5. **Alerts & Threat Log:** inspect persisted SQLite alerts (`backend/alerts.db`, currently `29` alerts / `127` scan statistics).
6. **Live Monitor (6th tab, elevated server only):**
   - Verify **`Admin Ready`**, **`Wi-Fi`** selected, **`Payload Retention: OFF`**, and **`Alert Logging: OFF`**.
   - Click **Start Capture** (confirm dialog), wait 15–30 s on authorized traffic, click **Stop Capture** (confirm dialog; flushes active flows).
   - Remember: `ATTACK` and `ANOMALY` are **model predictions**, not confirmed intrusions, and may overlap.

---

## 5. Regression Results & Integrity Verification (Step 4B-9)

| Check | Verified Result |
| :--- | :--- |
| Python syntax (`py_compile`, `12` backend/test files) | **PASS** |
| JavaScript syntax (`node --check frontend\app.js`) | **PASS** |
| Full `pytest backend\tests\ -v` (isolated temp SQLite DB) | **`37 passed, 1 skipped`** (`7.78 s`, exit `0`; 1 expected absent-Scapy skip) |
| Frozen model SHA-256 hashes & thresholds | **PASS** (`3 / 3 match=True`) |
| `ai_security_analyst.py` SHA-256 | **PASS** (`9557BC79BF9F4C5245A9ADF08E3AD8C8DE7636689F1AF459B451317CA2ED51D1`) |
| All tested FastAPI routes (`/api/health`, `/api/frozen/status`, `/api/ai/status`, `/api/overview`, `/api/models`, `/api/features`, `/api/samples`, `/api/alerts`, `/api/live/*`) | **PASS** (`HTTP 200`, strict RFC-8259 JSON on `/api/live/results`) |
| Frontend static assets (`/`, `/static/app.js`, `/static/styles.css`) | **PASS** (`HTTP 200`) |
| `requirements.txt` declared dependencies | **PASS** (`22 / 22` installed, incl. `scapy>=2.6,<3.0`) |
| SQLite `PRAGMA integrity_check` & counts | **PASS** (`ok`, `alerts=29`, `scan_stats=127`) |
| Live capture safety state | **PASS** (`running=False`, `payload_retained=False`, `log_alerts=False`) |
| Step 4B-7A/B live Wi-Fi capture | `2,049` packets, `110` flows, `38 ATTACK` / `78 ANOMALY` (`95` unique flagged), `0` drops/OOO/errors, `86 s`, `0` DB writes |
| Preserved `.bak` backups (excl. `venv`) | `25` files (incl. `requirements.txt.step4b10.bak`) |

---

## 6. Known Limitations, Pending Visual Checks & Future Work

### Known Limitations
- **Cross-day blind spots:** Frozen models detect `82.6%–85.3%` of held-out `DDoS`, but miss `PortScan` (`0.24%–2.00%`) and `Bot` (`0.00%–2.19%`).
- **One-Class SVM FPR drift:** Rose 4× from Thursday calibration (`2.00%`) to Friday test (`8.14%`).
- **Prevalence effect:** Friday (`41.08%`) vs. Thursday (`0.51%`) prevents direct cross-split AP comparison.
- **Live distribution shift:** Ordinary host traffic (DNS, HTTPS, background IPv6/SSDP) can trigger `ATTACK`/`ANOMALY` outputs on `Wi-Fi`; separate calibration is needed before operational use.
- **CICFlowMeter parity:** Synthetic and L4-only header/payload tests pass, but a direct benchmark against an external reference PCAP processed by upstream CICFlowMeter remains future work.
- **Qwen3:8B advisory caveats:** Occasionally characterizes raw rates/durations without a baseline and misattributed port `444` (IANA: `snpp`).
- **Existing Alerts tab formatting:** `Math.round(a.flow_bytes_s)` in the pre-existing Alerts tab renders `0` if a zero-duration alert (`NULL`) is logged (left untouched to preserve the existing 5 tabs).

### Pending Optional Browser Visual Checks
- [ ] Scroll down in **Live Monitor → All Flows** to visually confirm `live_00000108` displays `—` in both **Flow Bytes/s** and **Flow Packets/s** (underlying API strict-JSON and Node `liveFmtRate()` tests already pass).
- [ ] Select **Flagged Only** in **Live Monitor** and visually confirm `ATTACK` and `ANOMALY`-only rows render cleanly (`95` unique flagged rows verified via API).

### Future Improvements
- Separate **"Send live flow to Qwen AI Analyst"** button on **Live Monitor** rows.
- Null-safe `flow_bytes_s` display on the pre-existing **Alerts & Threat Log** tab.
- Higher-rate throughput/latency stress tests and live false-positive baseline analysis.
- Optional `git init` using the included `.gitignore` for version-controlled distribution.
