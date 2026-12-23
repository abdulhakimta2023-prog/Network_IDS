import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

ROOT = Path.cwd()

MODEL_PATH = (
    ROOT / "artifacts/models/step20k_one_class_svm"
    / "one_class_svm_candidate.joblib"
)
METADATA_PATH = (
    ROOT / "experiments/step20k_one_class_svm"
    / "one_class_svm_metadata.json"
)
VALIDATION_PATH = (
    ROOT / "data/processed/cicids2017/splits/validation.csv"
)

OUTPUT_DIR = ROOT / "experiments/step20k_one_class_svm"
METRICS_PATH = OUTPUT_DIR / "thursday_external_validation_metrics.json"
FAMILY_PATH = OUTPUT_DIR / "thursday_per_family_metrics.csv"

CHUNK_SIZE = 50000


def signed_log1p(X):
    X = np.asarray(X, dtype=np.float64)
    return np.sign(X) * np.log1p(np.abs(X))


def main():
    print("\n========== STEP 20K-E2: THURSDAY VALIDATION ==========")

    for path in (MODEL_PATH, METADATA_PATH, VALIDATION_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    for path in (METRICS_PATH, FAMILY_PATH):
        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing artifact: {path}"
            )

    with METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    feature_columns = metadata["feature_columns"]

    if metadata.get("external_thursday_used") is not False:
        raise RuntimeError("Unexpected metadata: Thursday was already used.")

    model = joblib.load(MODEL_PATH)

    required_columns = feature_columns + ["Label", "is_attack"]

    score_parts = []
    target_parts = []
    label_parts = []
    rows_seen = 0

    print("Source:", VALIDATION_PATH)
    print("Feature count:", len(feature_columns))
    print("Chunk size:", CHUNK_SIZE)
    print("Model: saved benign-only One-Class SVM")
    print("Refitting:", False)

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            VALIDATION_PATH,
            usecols=required_columns,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ),
        start=1,
    ):
        X = chunk[feature_columns].apply(
            pd.to_numeric,
            errors="raise",
        ).to_numpy(dtype=np.float64)

        y = pd.to_numeric(
            chunk["is_attack"],
            errors="raise",
        ).to_numpy(dtype=np.int8)

        labels = chunk["Label"].astype(str).to_numpy()

        if not set(np.unique(y)).issubset({0, 1}):
            raise RuntimeError("Unexpected target values in validation data.")

        finite_or_nan = np.isfinite(X) | np.isnan(X)
        if not finite_or_nan.all():
            raise RuntimeError("Validation features contain infinity.")

        decision = model.decision_function(X).ravel()
        anomaly_score = -decision

        if not np.isfinite(anomaly_score).all():
            raise RuntimeError("Model produced non-finite anomaly scores.")

        score_parts.append(anomaly_score)
        target_parts.append(y)
        label_parts.append(labels)

        rows_seen += len(chunk)

        print(
            f"Chunk {chunk_number}: {len(chunk):,} rows processed "
            f"(total {rows_seen:,})"
        )

    scores = np.concatenate(score_parts)
    y_true = np.concatenate(target_parts)
    labels = np.concatenate(label_parts)

    y_pred = (scores > 0).astype(np.int8)

    if len(y_true) != 438802:
        raise RuntimeError(
            f"Expected 438,802 Thursday rows; found {len(y_true):,}"
        )

    if set(np.unique(y_true)) != {0, 1}:
        raise RuntimeError("Thursday validation must contain both classes.")

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    metrics = {
        "experiment": "step20k_e2_thursday_external_validation",
        "dataset": "CIC-IDS2017",
        "source": str(VALIDATION_PATH),
        "model": str(MODEL_PATH),
        "model_refit_on_thursday": False,
        "preprocessing_refit_on_thursday": False,
        "rows": int(len(y_true)),
        "features": int(len(feature_columns)),
        "benign_rows": int((y_true == 0).sum()),
        "attack_rows": int((y_true == 1).sum()),
        "attack_prevalence": float(y_true.mean()),
        "threshold_rule": "anomaly_score > 0 predicts attack",
        "threshold": 0.0,
        "average_precision": float(
            average_precision_score(y_true, scores)
        ),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_positive_rate": float(fpr),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "anomaly_score_min": float(scores.min()),
        "anomaly_score_max": float(scores.max()),
        "anomaly_score_mean": float(scores.mean()),
        "anomaly_score_std": float(scores.std()),
        "friday_test_used": False,
    }

    family_rows = []

    for label in sorted(set(labels)):
        mask = labels == label
        count = int(mask.sum())
        attacks = int(y_true[mask].sum())

        if attacks == 0:
            family_rows.append({
                "label": label,
                "rows": count,
                "attack_rows": 0,
                "detected_attacks": 0,
                "attack_recall": None,
            })
            continue

        detected = int((y_pred[mask] == 1).sum())

        family_rows.append({
            "label": label,
            "rows": count,
            "attack_rows": attacks,
            "detected_attacks": detected,
            "attack_recall": float(detected / attacks),
        })

    family_df = pd.DataFrame(family_rows).sort_values(
        ["attack_rows", "label"],
        ascending=[False, True],
    )

    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    family_df.to_csv(FAMILY_PATH, index=False)

    print("\n========== THURSDAY EXTERNAL METRICS ==========")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\n========== PER-LABEL DETECTION ==========")
    print(family_df.to_string(index=False))

    print("\n========== STEP 20K-E2 COMPLETE ==========")
    print("Metrics:", METRICS_PATH)
    print("Per-family:", FAMILY_PATH)


if __name__ == "__main__":
    main()
