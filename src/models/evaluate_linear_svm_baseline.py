import csv
import json
from pathlib import Path

import joblib
import numpy as np

from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
)


ROOT = Path(__file__).resolve().parents[2]

MATRIX_DIR = (
    ROOT / "data/processed/cicids2017/internal_validation"
)

MODEL_PATH = (
    ROOT / "artifacts/models/linear_svm_sgd_baseline.joblib"
)

RESULT_DIR = ROOT / "experiments/results"

METRICS_PATH = (
    RESULT_DIR / "linear_svm_sgd_baseline_validation_metrics.json"
)

CURVE_PATH = (
    RESULT_DIR / "linear_svm_sgd_baseline_pr_curve.csv"
)

SCORES_PATH = (
    RESULT_DIR / "linear_svm_sgd_baseline_validation_scores.npy"
)

VALIDATION_ROWS = 247_747
N_FEATURES = 67
BATCH_SIZE = 20_000
DEFAULT_THRESHOLD = 0.0

EXPECTED_COUNTS = {
    0: 207_771,
    1: 39_976,
}


def open_matrix(name, rows, columns=None):
    path = MATRIX_DIR / name

    if not path.exists():
        raise FileNotFoundError(path)

    if columns is None:
        expected_size = rows
        shape = (rows,)
        dtype = np.uint8
    else:
        expected_size = rows * columns * 4
        shape = (rows, columns)
        dtype = np.float32

    if path.stat().st_size != expected_size:
        raise RuntimeError(
            f"Unexpected matrix size: {name}"
        )

    return np.memmap(
        path,
        dtype=dtype,
        mode="r",
        shape=shape,
    )


def main():
    outputs = [
        METRICS_PATH,
        CURVE_PATH,
        SCORES_PATH,
    ]

    existing = [str(p) for p in outputs if p.exists()]

    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing evaluation outputs:\n"
            + "\n".join(existing)
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("========== STEP 20A: LINEAR SVM EVALUATION ==========")

    model = joblib.load(MODEL_PATH)

    X = open_matrix(
        "internal_validation_X.dat",
        VALIDATION_ROWS,
        N_FEATURES,
    )

    y = open_matrix(
        "internal_validation_y.dat",
        VALIDATION_ROWS,
    )

    counts = np.bincount(y, minlength=2)

    actual_counts = {
        0: int(counts[0]),
        1: int(counts[1]),
    }

    if actual_counts != EXPECTED_COUNTS:
        raise RuntimeError(
            f"Unexpected validation class counts: {actual_counts}"
        )

    print("Validation rows:", VALIDATION_ROWS)
    print("Features:", N_FEATURES)
    print("Class counts:", actual_counts)

    # Calculate decision scores in memory-safe batches.
    scores = np.empty(VALIDATION_ROWS, dtype=np.float64)

    for start in range(0, VALIDATION_ROWS, BATCH_SIZE):
        end = min(start + BATCH_SIZE, VALIDATION_ROWS)

        scores[start:end] = model.decision_function(
            X[start:end]
        )

        print(f"Scored {end:,}/{VALIDATION_ROWS:,} rows")

    if not np.isfinite(scores).all():
        raise RuntimeError("Invalid decision scores detected.")

    # Default SVM threshold.
    predictions = (scores >= DEFAULT_THRESHOLD).astype(np.uint8)

    cm = confusion_matrix(
        y,
        predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    ap = average_precision_score(y, scores)
    roc_auc = roc_auc_score(y, scores)

    metrics = {
        "experiment": "linear_svm_sgd_baseline",
        "partition": "internal_validation",
        "validation_rows": VALIDATION_ROWS,
        "feature_count": N_FEATURES,
        "decision_threshold": DEFAULT_THRESHOLD,
        "threshold_policy": "default_svm_threshold_zero",
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, predictions)
        ),
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y, predictions, zero_division=0)
        ),
        "average_precision": float(ap),
        "roc_auc": float(roc_auc),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "classification_report": classification_report(
            y,
            predictions,
            labels=[0, 1],
            target_names=["BENIGN", "ATTACK"],
            output_dict=True,
            zero_division=0,
        ),
        "test_used": False,
    }

    # Precision-recall curve.
    precision, recall, thresholds = precision_recall_curve(
        y,
        scores,
    )

    with CURVE_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            "threshold",
            "precision",
            "recall",
            "f1_score",
        ])

        for i, threshold in enumerate(thresholds):
            p = float(precision[i])
            r = float(recall[i])

            denominator = p + r
            f1 = (
                2 * p * r / denominator
                if denominator > 0
                else 0.0
            )

            writer.writerow([
                float(threshold),
                p,
                r,
                f1,
            ])

    # Preserve decision scores for later threshold analysis.
    np.save(SCORES_PATH, scores)

    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n========== DEFAULT THRESHOLD RESULTS ==========")
    print("Threshold:", DEFAULT_THRESHOLD)
    print("Accuracy:", f"{metrics['accuracy']:.6f}")
    print("Balanced accuracy:", f"{metrics['balanced_accuracy']:.6f}")
    print("Precision:", f"{metrics['precision']:.6f}")
    print("Recall:", f"{metrics['recall']:.6f}")
    print("F1-score:", f"{metrics['f1_score']:.6f}")
    print("Average Precision:", f"{ap:.12f}")
    print("ROC-AUC:", f"{roc_auc:.6f}")

    print("\nCONFUSION MATRIX")
    print("                 Predicted BENIGN  Predicted ATTACK")
    print(f"Actual BENIGN    {tn:>15,}  {fp:>16,}")
    print(f"Actual ATTACK    {fn:>15,}  {tp:>16,}")

    print("\nOUTPUT FILES")
    print(METRICS_PATH)
    print(CURVE_PATH)
    print(SCORES_PATH)

    print("\nSTEP 20A: EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
