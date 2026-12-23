"""
Step 20J — Experiment 2: Train & Evaluate Matching Linear SVM (SGD hinge loss)
on data/processed/cicids2017/log_robust_internal/ and compare strictly against
the original baseline (linear_svm_sgd_baseline).

Does NOT touch baseline artifacts, original matrices, Thursday validation,
Friday test, or the dashboard.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]
MATRIX_DIR = ROOT / "data/processed/cicids2017/log_robust_internal"
MODEL_DIR = ROOT / "artifacts/models"
RESULT_DIR = ROOT / "experiments/results"
LOG_DIR = ROOT / "experiments/logs"

MODEL_PATH = MODEL_DIR / "linear_svm_sgd_log_robust.joblib"
METRICS_PATH = RESULT_DIR / "linear_svm_sgd_log_robust_metrics.csv"
METADATA_PATH = RESULT_DIR / "linear_svm_sgd_log_robust_metadata.json"
VAL_METRICS_PATH = RESULT_DIR / "linear_svm_sgd_log_robust_validation_metrics.json"
SCORES_PATH = RESULT_DIR / "linear_svm_sgd_log_robust_validation_scores.npy"
COMPARE_PATH = RESULT_DIR / "step20j_baseline_vs_log_robust_comparison.json"
LOG_PATH = LOG_DIR / "linear_svm_sgd_log_robust.log"

BASELINE_METRICS_PATH = RESULT_DIR / "linear_svm_sgd_baseline_validation_metrics.json"
BASELINE_SCORES_PATH = RESULT_DIR / "linear_svm_sgd_baseline_validation_scores.npy"
BASELINE_MODEL_PATH = MODEL_DIR / "linear_svm_sgd_baseline.joblib"

N_FEATURES = 67
TRAIN_ROWS = 1_403_902
VALIDATION_ROWS = 247_747
BATCH_SIZE = 8_192
EPOCHS = 5
RANDOM_SEED = 42

EXPECTED_TRAIN_COUNTS = {0: 1_177_371, 1: 226_531}
EXPECTED_VAL_COUNTS = {0: 207_771, 1: 39_976}


def log(msg: str) -> None:
    print(msg, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def open_matrix(name: str, rows: int, cols: int | None = None) -> np.memmap:
    path = MATRIX_DIR / name
    if not path.exists():
        raise FileNotFoundError(path)
    expected = rows if cols is None else rows * cols * 4
    if path.stat().st_size != expected:
        raise RuntimeError(f"Unexpected size for {name}: {path.stat().st_size} != {expected}")
    dtype = np.uint8 if cols is None else np.float32
    shape = (rows,) if cols is None else (rows, cols)
    return np.memmap(path, dtype=dtype, mode="r", shape=shape)


def score_all(model: SGDClassifier, X: np.memmap) -> np.ndarray:
    scores = np.empty(VALIDATION_ROWS, dtype=np.float64)
    for start in range(0, VALIDATION_ROWS, 20_000):
        end = min(start + 20_000, VALIDATION_ROWS)
        scores[start:end] = model.decision_function(X[start:end])
    return scores


def score_stats(scores: np.ndarray, model: SGDClassifier) -> dict:
    abs_s = np.abs(scores)
    return {
        "score_min": float(scores.min()),
        "score_max": float(scores.max()),
        "score_median": float(np.median(scores)),
        "score_abs_p95": float(np.percentile(abs_s, 95)),
        "score_abs_p99": float(np.percentile(abs_s, 99)),
        "score_abs_max": float(abs_s.max()),
        "coef_l2_norm": float(np.linalg.norm(model.coef_)),
        "coef_abs_max": float(np.max(np.abs(model.coef_))),
        "intercept": float(model.intercept_[0]),
    }


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    outputs = [MODEL_PATH, METRICS_PATH, METADATA_PATH, VAL_METRICS_PATH, SCORES_PATH, COMPARE_PATH, LOG_PATH]
    existing = [str(p) for p in outputs if p.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing Step 20J outputs:\n" + "\n".join(existing))

    log("========== STEP 20J: LINEAR SVM (SIGNED LOG1P + ROBUST) ==========")
    X_train = open_matrix("internal_train_X.dat", TRAIN_ROWS, N_FEATURES)
    y_train = open_matrix("internal_train_y.dat", TRAIN_ROWS)
    X_val = open_matrix("internal_validation_X.dat", VALIDATION_ROWS, N_FEATURES)
    y_val = open_matrix("internal_validation_y.dat", VALIDATION_ROWS)

    tc = np.bincount(y_train, minlength=2)
    vc = np.bincount(y_val, minlength=2)
    if {0: int(tc[0]), 1: int(tc[1])} != EXPECTED_TRAIN_COUNTS:
        raise RuntimeError("Training class counts mismatch.")
    if {0: int(vc[0]), 1: int(vc[1])} != EXPECTED_VAL_COUNTS:
        raise RuntimeError("Validation class counts mismatch.")

    class_weights = {
        0: TRAIN_ROWS / (2.0 * int(tc[0])),
        1: TRAIN_ROWS / (2.0 * int(tc[1])),
    }
    log(f"Training class weights: {class_weights}")

    # Exact same configuration as linear_svm_sgd_baseline
    model = SGDClassifier(
        loss="hinge",
        penalty="l2",
        alpha=0.0001,
        fit_intercept=True,
        max_iter=1,
        tol=None,
        shuffle=False,
        random_state=RANDOM_SEED,
        learning_rate="optimal",
        average=True,
    )

    rng = np.random.default_rng(RANDOM_SEED)
    best_ap = -1.0
    best_epoch = None
    history = []
    t_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        ep_t0 = time.time()
        indices = rng.permutation(TRAIN_ROWS)
        batches = 0
        for bnum, start in enumerate(range(0, TRAIN_ROWS, BATCH_SIZE), start=1):
            end = min(start + BATCH_SIZE, TRAIN_ROWS)
            bidx = indices[start:end]
            Xb = np.asarray(X_train[bidx], dtype=np.float32, order="C")
            yb = np.asarray(y_train[bidx], dtype=np.uint8)
            sw = np.where(yb == 1, class_weights[1], class_weights[0]).astype(np.float64)
            if epoch == 1 and bnum == 1:
                model.partial_fit(Xb, yb, classes=np.array([0, 1], dtype=np.uint8), sample_weight=sw)
            else:
                model.partial_fit(Xb, yb, sample_weight=sw)
            batches += 1

        val_scores = score_all(model, X_val)
        ap = float(average_precision_score(y_val, val_scores))
        ep_sec = round(time.time() - ep_t0, 2)
        history.append({"epoch": epoch, "validation_average_precision": ap, "batches": batches, "epoch_seconds": ep_sec})
        log(f"Epoch {epoch}/{EPOCHS}: validation AP={ap:.6f}, time={ep_sec:.2f}s")
        if ap > best_ap:
            best_ap = ap
            best_epoch = epoch
            joblib.dump(model, MODEL_PATH)
            log(f"  -> New best checkpoint saved (epoch={best_epoch}, AP={best_ap:.6f})")

    # Reload best checkpoint and evaluate fully
    best_model = joblib.load(MODEL_PATH)
    scores = score_all(best_model, X_val)
    if not np.isfinite(scores).all():
        raise RuntimeError("Non-finite decision scores detected.")
    preds = (scores >= 0.0).astype(np.uint8)
    tn, fp, fn, tp = confusion_matrix(y_val, preds, labels=[0, 1]).ravel()
    ap_final = float(average_precision_score(y_val, scores))
    roc_auc = float(roc_auc_score(y_val, scores))

    stability = score_stats(scores, best_model)

    val_metrics = {
        "experiment": "linear_svm_sgd_log_robust",
        "preprocessing": "raw signed log1p + internal_train median/IQR scaling (fallback 1.0)",
        "partition": "internal_validation",
        "validation_rows": VALIDATION_ROWS,
        "feature_count": N_FEATURES,
        "decision_threshold": 0.0,
        "threshold_policy": "default_svm_threshold_zero",
        "accuracy": float(accuracy_score(y_val, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_val, preds)),
        "precision": float(precision_score(y_val, preds, zero_division=0)),
        "recall": float(recall_score(y_val, preds, zero_division=0)),
        "f1_score": float(f1_score(y_val, preds, zero_division=0)),
        "average_precision": ap_final,
        "roc_auc": roc_auc,
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "numerical_stability": stability,
        "classification_report": classification_report(
            y_val, preds, labels=[0, 1], target_names=["BENIGN", "ATTACK"], output_dict=True, zero_division=0
        ),
        "test_used": False,
    }

    with METRICS_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "validation_average_precision", "batches", "epoch_seconds"])
        w.writeheader()
        w.writerows(history)

    METADATA_PATH.write_text(
        json.dumps(
            {
                "experiment": "linear_svm_sgd_log_robust",
                "algorithm": "SGDClassifier",
                "loss": "hinge",
                "training_partition": "internal_train",
                "validation_partition": "internal_validation",
                "test_used": False,
                "feature_count": N_FEATURES,
                "training_rows": TRAIN_ROWS,
                "validation_rows": VALIDATION_ROWS,
                "batch_size": BATCH_SIZE,
                "epochs_requested": EPOCHS,
                "best_epoch": best_epoch,
                "best_validation_average_precision": best_ap,
                "class_weights": class_weights,
                "random_seed": RANDOM_SEED,
                "epoch_history": history,
                "total_training_seconds": round(time.time() - t_start, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    VAL_METRICS_PATH.write_text(json.dumps(val_metrics, indent=2), encoding="utf-8")
    np.save(SCORES_PATH, scores)

    # Compare side-by-side with baseline
    base_metrics = json.loads(BASELINE_METRICS_PATH.read_text(encoding="utf-8"))
    base_scores = np.load(BASELINE_SCORES_PATH)
    base_model = joblib.load(BASELINE_MODEL_PATH)
    base_stability = score_stats(base_scores, base_model)

    comparison = {
        "baseline": {
            "metrics": {k: base_metrics[k] for k in ("accuracy", "balanced_accuracy", "precision", "recall", "f1_score", "average_precision", "roc_auc", "confusion_matrix")},
            "numerical_stability": base_stability,
        },
        "step_20j_log_robust": {
            "metrics": {k: val_metrics[k] for k in ("accuracy", "balanced_accuracy", "precision", "recall", "f1_score", "average_precision", "roc_auc", "confusion_matrix")},
            "numerical_stability": stability,
        },
    }
    COMPARE_PATH.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"{'METRIC':<26} {'BASELINE (Robust)':>20} {'STEP 20J (Log+Robust)':>24}")
    print("-" * 78)
    for k in ("average_precision", "roc_auc", "precision", "recall", "f1_score", "balanced_accuracy", "accuracy"):
        print(f"{k:<26} {base_metrics[k]:>20.6f} {val_metrics[k]:>24.6f}")
    print("-" * 78)
    for k in ("score_abs_p95", "score_abs_p99", "score_abs_max", "coef_l2_norm", "coef_abs_max"):
        print(f"{k:<26} {base_stability[k]:>20.4f} {stability[k]:>24.4f}")
    print("-" * 78)
    bcm = base_metrics["confusion_matrix"]
    ncm = val_metrics["confusion_matrix"]
    print(f"{'TN / FP':<26} {bcm['true_negative']:>9,} / {bcm['false_positive']:<8,} {ncm['true_negative']:>12,} / {ncm['false_positive']:<8,}")
    print(f"{'FN / TP':<26} {bcm['false_negative']:>9,} / {bcm['true_positive']:<8,} {ncm['false_negative']:>12,} / {ncm['true_positive']:<8,}")
    print("=" * 78)
    log("STEP 20J COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
