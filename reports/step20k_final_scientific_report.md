# Intelligent Network Intrusion Detection System (SVM) — Final Scientific Report (Step 20K-J)

> **Analysis-only report.** No models were retrained, no thresholds were adjusted, and the frozen Friday test set was **not** rerun or used for model selection.

## 1. Experimental Pipeline Summary
- **Dataset**: CIC-IDS2017 (`2,830,743` total records across Mon–Fri; duplicate-aware frozen splits).
- **Split Design**:
  - `internal_train`: `1,403,902` rows (BENIGN, FTP/SSH-Patator, DoS Hulk/GoldenEye/slowloris/Slowhttptest, Heartbleed)
  - `internal_validation`: `247,747` rows (same families, duplicate-group disjoint)
  - **Thursday external validation** (`validation.csv`): `438,802` rows (`436,586` BENIGN / `2,216` attacks, **0.51%** prevalence — Web Attacks & Infiltration)
  - **Friday final test** (`test.csv`): `703,245` rows (`414,322` BENIGN / `288,923` attacks, **41.08%** prevalence — DDoS, PortScan, Bot)
- **Key Preprocessing Breakthrough (Step 20J)**: Raw-feature signed `log1p` followed by `internal_train`-only median/IQR `RobustScaler` compressed extreme values (from `~1.2e8` to `~18.6`), reducing `score_abs_max` from **`3.18e15` → `83.59`** and lifting plain Linear SGD from **F1 `0.3986` → `0.9632`** (**AP `0.6761` → `0.9886`**, **ROC-AUC `0.7678` → `0.9980`**).
- **Leakage-Free Grouped CV (Steps 20K-D & D2)**: With `SimpleImputer → signed_log1p → RobustScaler → VarianceThreshold → SelectKBest → SVM` fitted **strictly inside each `StratifiedGroupKFold` fold** (`14,300` rows, `13,829` unique groups, `group_overlap = 0`):
  - Feature count matters far more than kernel complexity: keeping **`k='all'`** raised AP by ~0.08–0.09 across every kernel (`LinearSVC`: **`0.9966`**, `Polynomial SVC`: **`0.9955`**, `Linear-kernel SVC`: **`0.9955`**, `RBF SVC`: **`0.9947`**).
- **Independent Anomaly Branch (Step 20K-E)**: `OneClassSVM(kernel='rbf', nu=0.01, gamma=0.01)` fitted on **benign flows only**, with **no supervised feature selection** (grouped CV AP **`0.7031 ± 0.0127`**).

## 2. Frozen Model Selection (SHA-256 Verified Before Friday Evaluation)

| Frozen Model | Frozen Threshold (Thu 2% FPR) | SHA-256 |
| :--- | ---: | :--- |
| `primary_linear_kernel_svc` | `-1.0183340074776415` | `6A4FB4DA66D2006761B3B8AD976F7D6A9AB6F3E552F32A5086C2E572AC985E2D` |
| `secondary_linear_svm` | `-0.7234323098512272` | `A000AFEDCBDEE52C5321AC4045DEE250998F1882A57B189CA795B06E887932C5` |
| `independent_one_class_svm` | `-0.17796164135934323` | `306E4ED0D506957EAFAE27A15124224F4B321CD4AFC6953D933F73E5E4BB6E73` |

Verification flags confirmed in `friday_final_evaluation_metadata.json`:
- `final_test_used`: `True`
- `model_refit_on_friday`: `False`
- `preprocessing_refit_on_friday`: `False`
- `hyperparameter_tuning_on_friday`: `False`
- `threshold_adjustment_on_friday`: `False`
- `model_selection_using_friday`: `False`

## 3. Thursday Validation vs. Friday Final Test

| Model | Threshold | AP (Thu → Fri) | ROC-AUC (Thu → Fri) | Recall (Thu → Fri) | F1 (Thu → Fri) | FPR (Thu → Fri) |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| **Linear-kernel SVC (Primary)** | `-1.0183` | 0.1238 → **0.6621** (+0.5384) | 0.9579 → **0.5873** (-0.3706) | 91.79% → **38.91%** (-52.88 pp) | 0.3134 → **0.5472** (+0.2338) | 2.00% → **2.31%** (+0.31 pp) |
| **LinearSVC (Secondary)** | `-0.7234` | 0.1213 → **0.6657** (+0.5444) | 0.9667 → **0.5985** (-0.3682) | 84.03% → **37.62%** (-46.41 pp) | 0.2907 → **0.5347** (+0.2439) | 2.00% → **2.15%** (+0.16 pp) |
| **One-Class SVM (Anomaly)** | `-0.1780` | 0.0148 → **0.6316** (+0.6168) | 0.8276 → **0.7577** (-0.0699) | 5.10% → **37.15%** (+32.05 pp) | 0.0204 → **0.4992** (+0.4788) | 2.00% → **8.14%** (+6.14 pp) |

## 4. Friday Missed Attacks by Family

| Model | Attack Family | Total | Detected | Missed | Recall | Share of Missed |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Linear-kernel SVC (Primary) | `PortScan` | 158,930 | 3,177 | 155,753 | 2.00% | 88.2% |
| Linear-kernel SVC (Primary) | `DDoS` | 128,027 | 109,247 | 18,780 | 85.33% | 10.6% |
| Linear-kernel SVC (Primary) | `Bot` | 1,966 | 0 | 1,966 | 0.00% | 1.1% |
| LinearSVC (Secondary) | `PortScan` | 158,930 | 2,987 | 155,943 | 1.88% | 86.5% |
| LinearSVC (Secondary) | `DDoS` | 128,027 | 105,695 | 22,332 | 82.56% | 12.4% |
| LinearSVC (Secondary) | `Bot` | 1,966 | 0 | 1,966 | 0.00% | 1.1% |
| One-Class SVM (Anomaly) | `PortScan` | 158,930 | 379 | 158,551 | 0.24% | 87.3% |
| One-Class SVM (Anomaly) | `DDoS` | 128,027 | 106,909 | 21,118 | 83.51% | 11.6% |
| One-Class SVM (Anomaly) | `Bot` | 1,966 | 43 | 1,923 | 2.19% | 1.1% |

## 5. Key Scientific Findings & Limitations
1. **Primary vs. Secondary Supervised Model**: Under the frozen decision record, **`primary_linear_kernel_svc`** remains the selected primary model (`F1 = 0.5472`, `Recall = 38.91%`, `Precision = 92.15%`, `FPR = 2.31%`). **`secondary_linear_svm` (`LinearSVC`)** achieved slightly higher Friday AP (`0.6657` vs `0.6621`), ROC-AUC (`0.5985` vs `0.5873`), and slightly lower FPR (`2.15%` vs `2.31%`). This is reported honestly **without** changing model selection post-test.
2. **Threshold Transfer**: Thursday's `2.00%` FPR was a **calibration-set target**. On the independent Friday test set, both linear SVMs transferred closely (**`2.15%`** and **`2.31%`** FPR), whereas **`One-Class SVM` drifted 4× (`2.00% → 8.14%`)**.
3. **Held-out DDoS Scenario vs. Truly Unseen Attack Families**: All three frozen models detected **`82.56%–85.33%`** of Friday **`DDoS`** (`128,027` rows). Because the training set included other DoS families (`DoS Hulk`, `DoS GoldenEye`, `slowloris`, `Slowhttptest`), this demonstrates **generalization to a held-out DDoS scenario** — not universal zero-day detection.
4. **Major Blind Spots (`PortScan` & `Bot`)**: **`PortScan`** (`158,930` rows, `0.24%–2.00%` recall) and **`Bot`** (`1,966` rows, `0.00%–2.19%` recall) account for **`~87%–89%` of all missed Friday attacks** across all three frozen models.
5. **Prevalence Effect on AP vs. ROC-AUC**: Friday's attack prevalence (`41.08%`) is ~81× higher than Thursday's (`0.51%`). Higher prevalence mechanically elevates AP and precision baselines, so AP should **not** be compared directly across splits. The sharp ROC-AUC decline (`0.96 → 0.59` for linear SVMs) reflects weaker cross-day ranking discrimination on Friday's traffic mix; attributing it to a single family requires further score-distribution analysis.
6. **One-Class SVM Trade-off**: The independent anomaly branch retained the **highest Friday ROC-AUC (`0.7577`)** and caught **66.67% of Thursday `Infiltration`** (`24/36`), but suffered **4× FPR drift (`8.14%`)** on Friday and caught very few `PortScan` (`0.24%`) or `Bot` (`2.19%`) flows. No ensemble performance is claimed.

## 6. Generated Figures
- [thursday_vs_friday_metrics.png](figures/step20k/thursday_vs_friday_metrics.png)
- [per_family_recall_comparison.png](figures/step20k/per_family_recall_comparison.png)
- [missed_attacks_breakdown_friday.png](figures/step20k/missed_attacks_breakdown_friday.png)
- [step20j_preprocessing_impact.png](figures/step20k/step20j_preprocessing_impact.png)
