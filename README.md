# Intelligent Network Intrusion Detection System (SVM + One-Class SVM + Local AI Analyst)

An industry-oriented, research-audited **Network Intrusion Detection System** built on **CIC-IDS2017** featuring:
- **Leakage-free supervised SVM classifiers** (`Linear-kernel SVC`, `LinearSVC`, `Polynomial SVC`, `RBF SVC`) evaluated via duplicate-aware `StratifiedGroupKFold`.
- **Independent benign-only `One-Class SVM` anomaly detector** (no supervised feature selection).
- **SHA-256–verified frozen model pipeline** (Step 20K) evaluated strictly once on the untouched Friday test set (`703,245` flows).
- **FastAPI REST API** + **6-tab offline SOC Monitoring Dashboard** (including the authorized **Live Monitor** tab) with SQLite alert persistence and batch CSV scanning.
- **Authorized Real-Time Network Monitoring (Step 4B)**: metadata-only packet capture via Npcap 1.90 + Scapy 2.8.0, bounded queue, bidirectional TCP/UDP flow aggregation, CICFlowMeter-compatible 69-feature extraction, zero-duration JSON-safe handling, and frozen Step 20K scoring (`log_alerts=false` and `payload_retained=false` by default).
- **Optional Local Ollama `qwen3:8b` AI Security Analyst** (CPU mode, `num_gpu: 0`) that provides structured 4-section advisory triage briefs without ever altering SVM predictions or thresholds.

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Research & Manual Inspection Path"]
      A["CIC-IDS2017 Flow (69 raw features)"] --> B["FastAPI Backend (:8000 / :8010)"]
    end
    subgraph Live["Authorized Live Monitoring Path (Step 4B)"]
      L1["Authorized NIC (Wi-Fi)<br/>Npcap 1.90 + Scapy 2.8.0"] --> L2["Header Metadata Only<br/>(no payload retained)"]
      L2 --> L3["Bounded Queue (2048)<br/>drop counters"]
      L3 --> L4["FlowBuilder<br/>bidirectional TCP/UDP"]
      L4 --> L5["CICFeatureExtractor<br/>69 raw features (NaN on 0-dur)"]
      L5 --> B
    end
    B --> C["Primary Frozen Model<br/>Linear-kernel SVC (t = -1.0183)"]
    B --> D["Secondary Frozen Model<br/>LinearSVC (t = -0.7234)"]
    B --> E["Independent Anomaly Branch<br/>One-Class SVM (t = -0.1780)"]
    C & D & E --> F["6-Tab SOC Dashboard & Live Monitor<br/>(NaN/Inf -> JSON null -> UI '—')"]
    F -. Optional (log_alerts=true) .-> DB["SQLite alerts.db"]
    F -. Optional Advisory Request .-> G["Local Ollama Qwen3:8B<br/>(CPU, prediction_modified=false)"]
    G -. 4-Section Triage Brief .-> F
```

---

## Quick Start (Windows PowerShell 5.1)

### 1. Start the FastAPI Backend & SOC Dashboard
```powershell
cd D:\Network_IDS
.\venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```
- **SOC Dashboard**: http://127.0.0.1:8000
- **Interactive OpenAPI Docs**: http://127.0.0.1:8000/docs

### 2. Run Automated Tests
```powershell
cd D:\Network_IDS
.\venv\Scripts\python.exe -m pytest backend\tests\ -v
```
Latest verified result: **`37 passed, 1 skipped`** (`1` expected absent-Scapy test skip, since Scapy `2.8.0` is installed). *(Note: the pre-existing `test_api.py` tests append 2 rows per run to `scan_stats` under sources `pytest` and `pytest_frozen`; live-monitor tests use `log_alerts=false` or an isolated temporary SQLite DB.)*

### 3. Authorized Live Monitoring (Elevated Windows PowerShell Required)
Npcap `1.90` is installed with **Restrict Npcap driver access to Administrators only** checked, **WinPcap API-compatible Mode** unchecked, and **Raw 802.11** unchecked. Because IDE integrated terminals are typically non-elevated, launch Uvicorn from a **separate** elevated window (`Win + R` → `powershell` → `Ctrl + Shift + Enter`):
```powershell
if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw "STOP: This window is NOT running as Administrator."
}
Get-NetTCPConnection -LocalPort 8010 -State Listen -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty OwningProcess -Unique |
    ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }
cd D:\Network_IDS
.\venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8010
```
Open **http://127.0.0.1:8010** (`Ctrl + Shift + R`), go to the **Live Monitor** tab, and verify **`Admin Ready`**, **`Wi-Fi`** selected, **`Payload Retention: OFF`**, and **`Alert Logging: OFF`**. Live capture never auto-starts on server boot.

> **Important:** `ATTACK` and `ANOMALY` counts in Live Monitor are **frozen model predictions**, not confirmed intrusions, and may overlap. See [FINAL_PROJECT_REPORT.md](reports/FINAL_PROJECT_REPORT.md#5-real-time-network-monitoring-step-4b) for flow-extraction semantics, zero-duration `NaN → null → —` handling, and validation results.

### 4. Optional Local AI Analyst (Ollama + Qwen3:8B)
No external AI API key is used or required. Ensure local Ollama is running with `qwen3:8b` installed:
```powershell
ollama list
```
The backend connects to `http://127.0.0.1:11434` (`num_gpu: 0`, `think: false`, `num_predict: 1024`, `timeout: 240s`). If Ollama is stopped, the IDS continues operating normally and `POST /api/ai/analyze` returns `HTTP 503`.

---

## Key Experimental Results

### 1. Step 20J — Raw Signed `log1p` Preprocessing Impact (`internal_validation`, `n = 247,747`)
| Model | AP | ROC-AUC | Precision | Recall | F1 | Max `\|score\|` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`SGDClassifier`, RobustScaler only) | `0.6761` | `0.7678` | `0.2691` | `0.7684` | `0.3986` | `3.18 × 10¹⁵` |
| **Step 20J (Raw Signed `log1p` + RobustScaler)** | **`0.9886`** | **`0.9980`** | **`0.9323`** | **`0.9961`** | **`0.9632`** | **`83.59`** |

### 2. Step 20K-D / D2 — Leakage-Free Grouped CV (`StratifiedGroupKFold`, `14,300` rows, `13,829` groups, `group_overlap = 0`)
Each fold independently fits `SimpleImputer → signed_log1p → RobustScaler → VarianceThreshold → SelectKBest → SVM`.
- **`LinearSVC` (`k='all', C=5.0`)**: Mean CV AP **`0.996602`** *(vs. `0.9070` at `k=30`)*
- **`Polynomial SVC` (`k='all', C=5.0, degree=3, coef0=1.0`)**: Mean CV AP **`0.995507`**
- **`Linear-kernel SVC` (`k='all', C=5.0`)**: Mean CV AP **`0.995497`**
- **`RBF SVC` (`k='all', C=5.0, gamma=0.01`)**: Mean CV AP **`0.994667`**
- **`One-Class SVM` (`nu=0.01, gamma=0.01`, benign-only, no supervised selection)**: Mean CV AP **`0.703145 ± 0.012662`**

### 3. Step 20K-I — Final Evaluation on Untouched Friday Test (`n = 703,245`, prevalence `41.08%`)
Thresholds were calibrated strictly on Thursday benign flows (`2.0%` FPR target) and **SHA-256 frozen** before Friday evaluation.

| Frozen Model | Threshold | AP | ROC-AUC | Precision | Recall | F1 | FPR | `DDoS` | `PortScan` | `Bot` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`primary_linear_kernel_svc`** | `-1.0183` | `0.6621` | `0.5873` | `92.15%` | **`38.91%`** | **`0.5472`** | `2.31%` | **`85.33%`** | `2.00%` | `0.00%` |
| `secondary_linear_svm` | `-0.7234` | **`0.6657`** | `0.5985` | **`92.41%`** | `37.62%` | `0.5347` | **`2.15%`** | `82.56%` | `1.88%` | `0.00%` |
| `independent_one_class_svm` | `-0.1780` | `0.6316` | **`0.7577`** | `76.09%` | `37.15%` | `0.4992` | `8.14%` | `83.51%` | `0.24%` | **`2.19%`** |

> See [FINAL_PROJECT_REPORT.md](reports/FINAL_PROJECT_REPORT.md) and [step20k_final_scientific_report.md](reports/step20k_final_scientific_report.md) for full methodology, confusion matrices, delta tables, figures, and honest limitations.

---

## REST API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service status, historical & frozen model readiness |
| `GET` | `/api/frozen/status` | Frozen model inventory, 69-feature count, thresholds & SHA-256 hashes |
| `POST` | `/api/frozen/predict` | Score a flow via all 3 frozen Step 20K pipelines (labels optional) |
| `GET` | `/api/ai/status` | Check local Ollama & `qwen3:8b` availability |
| `POST` | `/api/ai/analyze` | Generate 4-section advisory brief (`HTTP 422` invalid, `HTTP 503` offline) |
| `GET` | `/api/overview`, `/api/models`, `/api/features`, `/api/samples` | Historical suite analytics & real sample flows |
| `POST` | `/api/predict`, `/api/predict/batch`, `/api/simulate` | Historical 67-feature classification, CSV scanning & traffic bursts |
| `GET` / `DELETE` | `/api/alerts` | Persistent SQLite alert log |
| `GET` | `/api/live/interfaces` | Enumerate Scapy/Npcap capture interfaces & process `is_admin` status |
| `GET` | `/api/live/status` | Capture state, privilege, privacy flags, queue depth, active flows & counters |
| `POST` | `/api/live/start` | Start authorized capture (`interface`, `model_key`, `idle_timeout_seconds`, `bpf_filter`, `log_alerts=false`) |
| `POST` | `/api/live/stop` | Stop capture, drain bounded queue & flush active flows through frozen pipelines |
| `GET` | `/api/live/results` | Recent metadata-only classified flows (`limit=1..200`, `only_flagged=false`); RFC-8259 JSON-safe |

### Live Monitor Dashboard Controls (6th Tab)
- **Privilege & privacy pills**: `STOPPED` / `RUNNING`, `Admin Ready` / `Admin Required` / `Server Disconnected`, `Payload Retention: OFF`, `Alert Logging: OFF` / `ON`.
- **Configuration**: interface dropdown (`Wi-Fi` prioritized/selected, `autocomplete="off"`), frozen supervised model (`primary_linear_kernel_svc` / `secondary_linear_svm`), idle timeout (`1–600 s`, default `120`), BPF filter (default `ip or ip6`), and `Log flagged flows to alerts.db` checkbox (default unchecked, `autocomplete="off"`).
- **Safe operation**: `window.confirm()` on Start, Stop, and enabling `log_alerts`; disabled buttons visibly dimmed (`.btn:disabled`); **2-second non-overlapping polling only while the tab is active** (paused on tab switch, hidden tab, or `pagehide`).
- **Flow table**: `All Flows` / `Flagged Only`, row limits `25 / 50 / 100 / 200`, undefined zero-duration rates (`Flow Bytes/s`, `Flow Packets/s`) rendered as **`—`** (never `0`, `null`, `NaN`, or `Infinity`).

---

## Live Capture & Offline Replay Highlights (Step 4B)
| Run | Packets (Enq / Unsup) | Flows | Predictions (Model Outputs) | Drops / OOO / Err | Duration | `alerts.db` Delta |
| :--- | :--- | ---: | :--- | :--- | ---: | :--- |
| Offline synthetic PCAP (4B-5D) | `6` (`6 / 0`) | `2` | TCP/UDP replay through 3 frozen models | `0 / 0 / 0` | Offline | `0` (`15 / 15`) |
| Wi-Fi smoke test (4B-6C) | `1,710` (`1,706 / 4`) | `240` | `30 ATTACK`, `30 ANOMALY` | `0 / 0 / 0` | `69 s` (`08:24:46–08:25:55`) | `0` (`29 / 123`) |
| Elevated dashboard capture (4B-7A/B) | `2,049` (`2,037 / 12`) | `110` | `38 ATTACK`, `78 ANOMALY` (`95` unique flagged) | `0 / 0 / 0` | `86 s` (`08:40:16–08:41:42`) | `0` (`29 / 127`*) |

*\*Pre-existing `test_api.py` runs added `+4` `scan_stats` rows between 4B-6C and 4B-7A/B; the live captures added `0` rows to `alerts` or `scan_stats`.*
- **Zero-duration JSON safety**: All `12` zero-duration flows in the 4B-7A/B capture keep `NaN` inside `features_dict_to_frozen_array()` for `SimpleImputer`, emit JSON `null` in `/api/live/results`, store SQL `NULL` if `log_alerts=true`, and format as `—` in `liveFmtRate()`.
- **Pending browser visual sign-off**: scrolling to `live_00000108` to visually confirm `—` in both rate columns and inspecting the `Flagged Only` filter in Chrome remain recorded as pending (underlying API strict-JSON and Node formatter checks pass).

---

## Live Demonstration Checklist
1. Open **http://127.0.0.1:8010** (`Ctrl + Shift + R`).
2. Browse **Security Overview**, **SVM Kernel Comparison**, **One-Class Anomaly**, and **Alerts & Threat Log**.
3. In **Live Traffic Inspector**:
   - Confirm AI badge reads **`qwen3:8b Ready (CPU)`**.
   - Select **`Step 20K Frozen Primary (Linear-kernel SVC)`** and **`validation_037`**.
   - Click **Classify Connection** → expected: `BENIGN` (primary & secondary SVMs), **`ANOMALY`** (One-Class SVM), severity **`MEDIUM`**.
   - Click **Analyze with Qwen AI Analyst** (~60–95 s on CPU) → view the 4-section brief and confirm `prediction_modified=false`, `thresholds_modified=false`, `truncated=false`.
4. In **Live Monitor** (when launched elevated): confirm `Admin Ready`, `Wi-Fi` selected, `Payload Retention: OFF`, `Alert Logging: OFF`, and clean Start/Stop flow table updates (keeping capture stopped when finished).

---

## Key Limitations (Reported Honestly)
- **Attack-family blind spots**: Frozen models detect **`82.6%–85.3%`** of held-out `DDoS` (similar to training DoS families), but miss **`PortScan` (`0.24%–2.00%`)** and **`Bot` (`0.00%–2.19%`)**.
- **One-Class SVM drift**: FPR rose 4× from Thursday calibration (`2.00%`) to Friday test (`8.14%`).
- **Prevalence difference**: Friday (`41.08%`) vs. Thursday (`0.51%`) prevents direct cross-split AP comparison.
- **Live distribution shift**: Ordinary host traffic (e.g., DNS, HTTPS, SSDP/IPv6) on `Wi-Fi` can trigger `ATTACK`/`ANOMALY` predictions because live traffic differs substantially from CIC-IDS2017 lab captures. Separate calibration and validation are required before operational use.
- **CICFlowMeter parity scope**: Empirically verified quirks and L4-only header/payload rules are implemented, but a full packet-level comparison against an external reference PCAP processed by CICFlowMeter has not yet been performed.
- **LLM analyst caveats**: Local `qwen3:8b` is advisory only — during live testing it occasionally characterized raw rates/durations without a supplied baseline and misattributed TCP/UDP port `444` (IANA: `snpp`).
- **Existing Alerts tab null formatting**: In the pre-existing Alerts tab, `Math.round(a.flow_bytes_s)` coerces `null` to `0` if a zero-duration flow is ever logged with `log_alerts=true` (left untouched during Step 4B-7 to preserve existing tabs).

---

## Project Layout
```text
Network_IDS/
├── artifacts\models\step20k_frozen\   # 3 SHA-256–verified frozen pipelines
├── backend\app\
│   ├── main.py                        # FastAPI app & mounted /api/live/* router
│   ├── routes\live.py                 # Isolated live-monitoring endpoints + _sanitize_json
│   └── services\
│       ├── inference.py               # Historical (67) + Frozen Step 20K (69) + finite-float safety
│       ├── ai_security_analyst.py     # Local Ollama Qwen3:8B advisory analyst
│       ├── flow_builder.py            # Bidirectional TCP/UDP FlowBuilder (no payload)
│       ├── cic_feature_extractor.py   # 69-feature CICFlowMeter-compatible extractor
│       ├── offline_replay.py          # Observation & PCAP replay adapter (log_alert=false)
│       └── live_monitor.py            # Bounded-queue Scapy capture engine
├── backend\tests\                     # 38 tests (37 passed, 1 expected absent-Scapy skip)
│   ├── test_api.py
│   ├── test_cic_feature_extractor.py
│   ├── test_live_monitor.py
│   └── test_offline_replay.py
├── data\processed\cicids2017\         # Frozen splits, Step 20J matrices, Step 20K sample
├── experiments\                       # Complete reproducible logs, CSVs, JSONs & freeze record
├── frontend\                          # Offline 6-tab SOC dashboard + Live Monitor tab
├── reports\
│   ├── FINAL_PROJECT_REPORT.md        # Complete academic submission report
│   ├── step20k_final_scientific_report.md
│   ├── step20k_final_tables\          # Delta & missed-attack CSV tables
│   └── figures\step20k\               # Publication-ready PNG charts
└── src\                               # Preprocessing, modeling & analysis scripts
```
