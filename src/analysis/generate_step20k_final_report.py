"""
Step 20K-J: Final Scientific Analysis & Report Generator (ANALYSIS ONLY).

Reads ONLY previously saved CSV/JSON experiment artifacts.
Does NOT retrain models, alter thresholds, rerun Friday test, or overwrite
any completed experiment artifact.

Outputs:
  - reports/step20k_final_tables/thursday_vs_friday_delta.csv
  - reports/step20k_final_tables/friday_missed_attacks_breakdown.csv
  - reports/figures/step20k/*.png
  - reports/step20k_final_scientific_report.md
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
TAB_DIR = ROOT / "reports/step20k_final_tables"
FIG_DIR = ROOT / "reports/figures/step20k"
REPORT_PATH = ROOT / "reports/step20k_final_scientific_report.md"

STEP20J_COMP = ROOT / "experiments/results/step20j_baseline_vs_log_robust_comparison.json"
CV_D_RES = ROOT / "experiments/step20k_grouped_cv/step20k_supervised_cv_results.csv"
CV_D2_RES = ROOT / "experiments/step20k_kernel_fair/kernel_fair_comparison.csv"
OC_CV_RES = ROOT / "experiments/step20k_one_class_svm/one_class_svm_grouped_cv_results.csv"
THU_THRESH = ROOT / "experiments/step20k_threshold_analysis/thursday_threshold_metrics.csv"
THU_FAM = ROOT / "experiments/step20k_threshold_analysis/thursday_threshold_per_family.csv"
DECISION_PATH = ROOT / "experiments/step20k_threshold_analysis/frozen_model_selection_decision.json"
FRI_METRICS = ROOT / "experiments/step20k_friday_final/friday_final_metrics.csv"
FRI_FAM = ROOT / "experiments/step20k_friday_final/friday_final_per_family.csv"
FRI_META = ROOT / "experiments/step20k_friday_final/friday_final_evaluation_metadata.json"

NAME_MAP = {
    "primary_linear_kernel_svc": ("linear_kernel_svc", "Linear-kernel SVC (Primary)"),
    "secondary_linear_svm": ("linear_svm", "LinearSVC (Secondary)"),
    "independent_one_class_svm": ("one_class_svm", "One-Class SVM (Anomaly)"),
}


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def main() -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    step20j = load_json(STEP20J_COMP)
    decision = load_json(DECISION_PATH)
    fri_meta = load_json(FRI_META)

    thu_t = pd.read_csv(THU_THRESH)
    thu_f = pd.read_csv(THU_FAM)
    fri_m = pd.read_csv(FRI_METRICS)
    fri_f = pd.read_csv(FRI_FAM)
    d2_df = pd.read_csv(CV_D2_RES)

    # ── 1. Thursday vs Friday delta table ──────────────────────────────────
    delta_rows = []
    for fri_key, (thu_key, label) in NAME_MAP.items():
        tr = thu_t[(thu_t["model"] == thu_key) & (thu_t["policy"] == "relaxed_fpr_2.0pct")].iloc[0]
        fr = fri_m[fri_m["model"] == fri_key].iloc[0]
        row = {
            "frozen_model": fri_key,
            "display_name": label,
            "threshold": float(fr["threshold"]),
        }
        for col, tcol in [
            ("ap", "average_precision"),
            ("roc_auc", "roc_auc"),
            ("precision", "precision"),
            ("recall", "recall"),
            ("f1", "f1"),
            ("fpr", "actual_fpr"),
        ]:
            tv = float(tr[tcol])
            fv = float(fr["false_positive_rate" if col == "fpr" else tcol])
            diff = fv - tv
            rel = (diff / tv * 100.0) if tv != 0 else np.nan
            row[f"thu_{col}"] = tv
            row[f"fri_{col}"] = fv
            row[f"abs_delta_{col}"] = diff
            row[f"rel_delta_{col}_pct"] = rel
        delta_rows.append(row)

    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(TAB_DIR / "thursday_vs_friday_delta.csv", index=False)

    # ── 2. Friday missed attacks breakdown ─────────────────────────────────
    missed_rows = []
    for fri_key, (_, label) in NAME_MAP.items():
        sub = fri_f[fri_f["model"] == fri_key].copy()
        total_missed = int(sub["missed_attacks"].sum())
        for _, r in sub.iterrows():
            missed_rows.append({
                "model": fri_key,
                "display_name": label,
                "attack_family": r["attack_family"],
                "attack_rows": int(r["attack_rows"]),
                "detected_attacks": int(r["detected_attacks"]),
                "missed_attacks": int(r["missed_attacks"]),
                "attack_recall": float(r["attack_recall"]),
                "share_of_total_missed_pct": float(r["missed_attacks"] / total_missed * 100.0) if total_missed else 0.0,
            })
    missed_df = pd.DataFrame(missed_rows)
    missed_df.to_csv(TAB_DIR / "friday_missed_attacks_breakdown.csv", index=False)

    # ── 3. Figures ─────────────────────────────────────────────────────────
    sns.set_theme(style="darkgrid")

    # Fig 1: Thursday vs Friday metrics
    metrics_plot = [("ap", "AP"), ("roc_auc", "ROC-AUC"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("fpr", "FPR")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    x = np.arange(len(metrics_plot))
    w = 0.36
    for ax, (_, row) in zip(axes, delta_df.iterrows()):
        tv = [row[f"thu_{m}"] for m, _ in metrics_plot]
        fv = [row[f"fri_{m}"] for m, _ in metrics_plot]
        ax.bar(x - w / 2, tv, w, label="Thursday (cal. 2% FPR)", color="#38bdf8")
        ax.bar(x + w / 2, fv, w, label="Friday (final test)", color="#f97316")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in metrics_plot], rotation=20, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_title(row["display_name"], fontsize=11, fontweight="bold")
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Step 20K-J: Thursday Validation (2% FPR Target) vs. Friday Final Test", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "thursday_vs_friday_metrics.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Fig 2: Per-family recall (Thursday + Friday)
    fam_plot_rows = []
    for fri_key, (thu_key, label) in NAME_MAP.items():
        ts = thu_f[(thu_f["model"] == thu_key) & (thu_f["policy"] == "relaxed_fpr_2.0pct")]
        for _, r in ts.iterrows():
            fam_plot_rows.append({"model": label, "family": f"Thu: {r['label'].replace(chr(65533), '-')}", "recall": float(r["recall"])})
        fs = fri_f[fri_f["model"] == fri_key]
        for _, r in fs.iterrows():
            fam_plot_rows.append({"model": label, "family": f"Fri: {r['attack_family']}", "recall": float(r["attack_recall"])})
    fp_df = pd.DataFrame(fam_plot_rows)
    piv = fp_df.pivot(index="family", columns="model", values="recall")
    ax = piv.plot(kind="barh", figsize=(10.5, 5.8), color=["#a78bfa", "#38bdf8", "#34d399"])
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Recall (Frozen Thursday Thresholds)")
    ax.set_ylabel("")
    ax.set_title("Per-Family Attack Recall: Thursday Validation vs. Friday Final Test", fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "per_family_recall_comparison.png", dpi=150)
    plt.close()

    # Fig 3: Friday missed attacks stacked bar
    mpiv = missed_df.pivot(index="display_name", columns="attack_family", values="missed_attacks")
    ax = mpiv.plot(kind="bar", stacked=True, figsize=(9.5, 5.0), color=["#fbbf24", "#f87171", "#818cf8"])
    ax.set_ylabel("Missed Attack Flows (count)")
    ax.set_xlabel("")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=12, ha="right")
    ax.set_title("Friday Final Test: Missed Attacks by Family (PortScan & Bot Dominate)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "missed_attacks_breakdown_friday.png", dpi=150)
    plt.close()

    # Fig 4: Step 20J preprocessing impact (internal validation)
    bm = step20j["baseline"]["metrics"]
    jm = step20j["step_20j_log_robust"]["metrics"]
    keys = [("average_precision", "AP"), ("roc_auc", "ROC-AUC"), ("precision", "Precision"), ("recall", "Recall"), ("f1_score", "F1"), ("balanced_accuracy", "Bal. Acc")]
    xk = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.bar(xk - 0.19, [bm[k] for k, _ in keys], 0.38, label="Baseline (Robust only)", color="#64748b")
    ax.bar(xk + 0.19, [jm[k] for k, _ in keys], 0.38, label="Step 20J (Raw Signed log1p + Robust)", color="#10b981")
    ax.set_xticks(xk)
    ax.set_xticklabels([lbl for _, lbl in keys])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Step 20J Preprocessing Impact (Internal Validation, Linear SGD, 67 Features)", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "step20j_preprocessing_impact.png", dpi=150)
    plt.close()

    # ── 4. Build final markdown scientific report ──────────────────────────
    def fmt_pct(v: float) -> str:
        return f"{v * 100:.2f}%"

    delta_md = "\n".join(
        f"| **{r['display_name']}** | `{r['threshold']:.4f}` | "
        f"{r['thu_ap']:.4f} → **{r['fri_ap']:.4f}** ({r['abs_delta_ap']:+.4f}) | "
        f"{r['thu_roc_auc']:.4f} → **{r['fri_roc_auc']:.4f}** ({r['abs_delta_roc_auc']:+.4f}) | "
        f"{fmt_pct(r['thu_recall'])} → **{fmt_pct(r['fri_recall'])}** ({r['abs_delta_recall']*100:+.2f} pp) | "
        f"{r['thu_f1']:.4f} → **{r['fri_f1']:.4f}** ({r['abs_delta_f1']:+.4f}) | "
        f"{fmt_pct(r['thu_fpr'])} → **{fmt_pct(r['fri_fpr'])}** ({r['abs_delta_fpr']*100:+.2f} pp) |"
        for _, r in delta_df.iterrows()
    )

    missed_md = "\n".join(
        f"| {r['display_name']} | `{r['attack_family']}` | {r['attack_rows']:,} | {r['detected_attacks']:,} | {r['missed_attacks']:,} | {fmt_pct(r['attack_recall'])} | {r['share_of_total_missed_pct']:.1f}% |"
        for _, r in missed_df.iterrows()
    )

    hash_md = "\n".join(
        f"| `{m['name']}` | `{m['threshold']}` | `{m['sha256']}` |"
        for m in decision["models"]
    )

    report = f"""# Intelligent Network Intrusion Detection System (SVM) — Final Scientific Report (Step 20K-J)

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
{hash_md}

Verification flags confirmed in `friday_final_evaluation_metadata.json`:
- `final_test_used`: `{fri_meta['final_test_used']}`
- `model_refit_on_friday`: `{fri_meta['model_refit_on_friday']}`
- `preprocessing_refit_on_friday`: `{fri_meta['preprocessing_refit_on_friday']}`
- `hyperparameter_tuning_on_friday`: `{fri_meta['hyperparameter_tuning_on_friday']}`
- `threshold_adjustment_on_friday`: `{fri_meta['threshold_adjustment_on_friday']}`
- `model_selection_using_friday`: `{fri_meta['model_selection_using_friday']}`

## 3. Thursday Validation vs. Friday Final Test

| Model | Threshold | AP (Thu → Fri) | ROC-AUC (Thu → Fri) | Recall (Thu → Fri) | F1 (Thu → Fri) | FPR (Thu → Fri) |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
{delta_md}

## 4. Friday Missed Attacks by Family

| Model | Attack Family | Total | Detected | Missed | Recall | Share of Missed |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
{missed_md}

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
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    print("STEP 20K-J ANALYSIS COMPLETED SUCCESSFULLY")
    print("Report :", REPORT_PATH)
    print("Tables :", TAB_DIR)
    print("Figures:", FIG_DIR)


if __name__ == "__main__":
    main()
