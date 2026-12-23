"""
Step 20K-G: FPR-Bounded Threshold Analysis on Thursday External Validation.

Evaluates all 5 saved Step 20K candidates (4 supervised + 1 One-Class SVM) at:
  - default threshold = 0.0 (baseline)
  - strict max benign FPR = 0.5%
  - primary max benign FPR = 1.0%
  - higher-detection max benign FPR = 2.0%

Thresholds are computed strictly from Thursday BENIGN scores (validation-derived).
Zero model refitting. Friday test remains completely untouched.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path.cwd()
SPLIT_PATH = ROOT / "data/processed/cicids2017/splits/validation.csv"
OC_METADATA_PATH = ROOT / "experiments/step20k_one_class_svm/one_class_svm_metadata.json"

CANDIDATES = {
    "linear_svm": (
        "supervised",
        ROOT / "artifacts/models/step20k_grouped_cv/linear_svm_cv_candidate.joblib",
    ),
    "linear_kernel_svc": (
        "supervised",
        ROOT / "artifacts/models/step20k_kernel_fair/linear_kernel_svc_candidate.joblib",
    ),
    "polynomial_kernel_svc": (
        "supervised",
        ROOT / "artifacts/models/step20k_kernel_fair/polynomial_kernel_svc_candidate.joblib",
    ),
    "rbf_kernel_svc": (
        "supervised",
        ROOT / "artifacts/models/step20k_kernel_fair/rbf_kernel_svc_candidate.joblib",
    ),
    "one_class_svm": (
        "unsupervised",
        ROOT / "artifacts/models/step20k_one_class_svm/one_class_svm_candidate.joblib",
    ),
}

OUTPUT_DIR = ROOT / "experiments/step20k_threshold_analysis"
METRICS_PATH = OUTPUT_DIR / "thursday_threshold_metrics.csv"
FAMILY_PATH = OUTPUT_DIR / "thursday_threshold_per_family.csv"
METADATA_PATH = OUTPUT_DIR / "thursday_threshold_metadata.json"

CHUNK_SIZE = 50_000
EXPECTED_ROWS = 438_802
FPR_TARGETS = [
    ("strict_fpr_0.5pct", 0.005),
    ("primary_fpr_1.0pct", 0.010),
    ("relaxed_fpr_2.0pct", 0.020),
]


def signed_log1p(X):
    X = np.asarray(X, dtype=np.float64)
    return np.sign(X) * np.log1p(np.abs(X))


def threshold_for_max_fpr(benign_scores: np.ndarray, max_fpr: float) -> float:
    """Return smallest threshold t such that mean(benign_scores > t) <= max_fpr."""
    n = len(benign_scores)
    max_fp = int(np.floor(max_fpr * n))
    if max_fp <= 0:
        return float(np.max(benign_scores))
    # Sort descending: index max_fp is the largest score allowed to be <= threshold
    s_sorted = np.sort(benign_scores)[::-1]
    return float(s_sorted[max_fp])


def main() -> None:
    print("\n========== STEP 20K-G: THURSDAY THRESHOLD ANALYSIS ==========")
    for path in (METRICS_PATH, FAMILY_PATH, METADATA_PATH):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    oc_meta = json.loads(OC_METADATA_PATH.read_text(encoding="utf-8"))
    feature_columns = list(oc_meta["feature_columns"])

    models = {}
    for name, (mtype, path) in CANDIDATES.items():
        if not path.exists():
            raise FileNotFoundError(path)
        models[name] = (mtype, joblib.load(path))
        print(f"Loaded {name} ({mtype}): {path.name}")

    score_parts = {name: [] for name in models}
    target_parts = []
    label_parts = []
    rows_seen = 0

    usecols = feature_columns + ["Label", "is_attack"]
    for chunk in pd.read_csv(SPLIT_PATH, usecols=usecols, chunksize=CHUNK_SIZE, low_memory=False):
        X = chunk[feature_columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
        y = pd.to_numeric(chunk["is_attack"], errors="raise").to_numpy(dtype=np.int8)
        labels = chunk["Label"].astype(str).to_numpy()
        for name, (mtype, model) in models.items():
            raw = model.decision_function(X).ravel()
            # Higher score always means more likely attack/anomaly
            scores = -raw if mtype == "unsupervised" else raw
            score_parts[name].append(scores)
        target_parts.append(y)
        label_parts.append(labels)
        rows_seen += len(chunk)

    if rows_seen != EXPECTED_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_ROWS} rows, got {rows_seen}")

    y_true = np.concatenate(target_parts)
    labels = np.concatenate(label_parts)
    benign_mask = y_true == 0
    attack_labels = sorted(lbl for lbl in set(labels) if int(y_true[labels == lbl].sum()) > 0)

    metric_rows = []
    family_rows = []

    for name, (mtype, _) in models.items():
        scores = np.concatenate(score_parts[name])
        benign_scores = scores[benign_mask]
        ap = float(average_precision_score(y_true, scores))
        auc = float(roc_auc_score(y_true, scores))

        policies = [("default_zero", None, 0.0)]
        for pol_name, fpr_cap in FPR_TARGETS:
            t = threshold_for_max_fpr(benign_scores, fpr_cap)
            policies.append((pol_name, fpr_cap, t))

        for pol_name, fpr_cap, thresh in policies:
            y_pred = (scores > thresh).astype(np.int8)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
            actual_fpr = fp / (fp + tn) if (fp + tn) else 0.0
            metric_rows.append({
                "model": name,
                "model_type": mtype,
                "policy": pol_name,
                "target_max_fpr": fpr_cap,
                "threshold": float(thresh),
                "actual_fpr": float(actual_fpr),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                "average_precision": ap,
                "roc_auc": auc,
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            })

            for lbl in attack_labels:
                m = labels == lbl
                n_att = int(y_true[m].sum())
                det = int((y_pred[m] == 1).sum())
                family_rows.append({
                    "model": name,
                    "policy": pol_name,
                    "threshold": float(thresh),
                    "label": lbl,
                    "attack_rows": n_att,
                    "detected": det,
                    "missed": n_att - det,
                    "recall": float(det / n_att),
                })

    mdf = pd.DataFrame(metric_rows)
    fdf = pd.DataFrame(family_rows)
    mdf.to_csv(METRICS_PATH, index=False)
    fdf.to_csv(FAMILY_PATH, index=False)

    meta = {
        "experiment": "step20k_g_thursday_fpr_threshold_analysis",
        "source": str(SPLIT_PATH),
        "rows_evaluated": int(rows_seen),
        "benign_rows": int(benign_mask.sum()),
        "attack_rows": int((y_true == 1).sum()),
        "primary_policy": "primary_fpr_1.0pct",
        "fpr_targets": [p[1] for p in FPR_TARGETS],
        "threshold_origin": "validation_derived_from_thursday_benign_only",
        "model_refit_on_thursday": False,
        "friday_test_used": False,
        "metrics_path": str(METRICS_PATH),
        "per_family_path": str(FAMILY_PATH),
    }
    METADATA_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n========== PRIMARY OPERATING POINT (MAX BENIGN FPR = 1.0%) ==========")
    p1 = mdf[mdf["policy"] == "primary_fpr_1.0pct"].sort_values("f1", ascending=False)
    print(p1[["model", "threshold", "actual_fpr", "precision", "recall", "f1", "fp", "tp", "fn"]].to_string(index=False))

    print("\n========== ALL POLICIES SUMMARY ==========")
    print(mdf[["model", "policy", "threshold", "actual_fpr", "precision", "recall", "f1", "fp", "tp", "fn"]].to_string(index=False))

    print("\n========== PER-FAMILY RECALL AT MAX BENIGN FPR = 1.0% ==========")
    fp1 = fdf[fdf["policy"] == "primary_fpr_1.0pct"].pivot(index="label", columns="model", values="recall")
    print(fp1.round(4).to_string())

    print("\n========== STEP 20K-G COMPLETE ==========")
    print("Metrics:", METRICS_PATH)
    print("Per-family:", FAMILY_PATH)
    print("Metadata:", METADATA_PATH)


if __name__ == "__main__":
    main()
