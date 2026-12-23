import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path.cwd()

TEST_PATH = ROOT / "data/processed/cicids2017/splits/test.csv"

DECISION_PATH = (
    ROOT / "experiments/step20k_threshold_analysis"
    / "frozen_model_selection_decision.json"
)

OC_METADATA_PATH = (
    ROOT / "experiments/step20k_one_class_svm"
    / "one_class_svm_metadata.json"
)

OUTPUT_DIR = ROOT / "experiments/step20k_friday_final"

METRICS_PATH = OUTPUT_DIR / "friday_final_metrics.csv"
FAMILY_PATH = OUTPUT_DIR / "friday_final_per_family.csv"
METADATA_PATH = OUTPUT_DIR / "friday_final_evaluation_metadata.json"

EXPECTED_ROWS = 703245
CHUNK_SIZE = 50000

MODEL_CONFIG = {
    "primary_linear_kernel_svc": {
        "file": ROOT / "artifacts/models/step20k_frozen"
        / "primary_linear_kernel_svc.joblib",
        "score_type": "decision_function",
    },
    "secondary_linear_svm": {
        "file": ROOT / "artifacts/models/step20k_frozen"
        / "secondary_linear_svm.joblib",
        "score_type": "decision_function",
    },
    "independent_one_class_svm": {
        "file": ROOT / "artifacts/models/step20k_frozen"
        / "independent_one_class_svm.joblib",
        "score_type": "negative_decision_function",
    },
}


def signed_log1p(X):
    X = np.asarray(X, dtype=np.float64)
    return np.sign(X) * np.log1p(np.abs(X))


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest().upper()


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def main():
    print("\n========== STEP 20K-I: FRIDAY FINAL EVALUATION ==========")

    for path in (TEST_PATH, DECISION_PATH, OC_METADATA_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists. "
            f"Refusing to overwrite: {OUTPUT_DIR}"
        )

    decision = load_json(DECISION_PATH)

    if decision.get("friday_test_used") is not False:
        raise RuntimeError(
            "Decision record does not confirm Friday was untouched."
        )

    if decision.get("friday_test_status") != "UNTOUCHED":
        raise RuntimeError(
            "Decision record Friday status is not UNTOUCHED."
        )

    if decision.get("threshold_origin") != (
        "validation_derived_from_thursday_benign_only"
    ):
        raise RuntimeError("Unexpected threshold origin.")

    frozen_records = {
        item["name"]: item
        for item in decision["models"]
    }

    if set(frozen_records) != set(MODEL_CONFIG):
        raise RuntimeError(
            "Frozen model names do not match the evaluation configuration."
        )

    oc_metadata = load_json(OC_METADATA_PATH)
    feature_columns = list(oc_metadata["feature_columns"])

    if len(feature_columns) != 69:
        raise RuntimeError(
            f"Expected 69 features; found {len(feature_columns)}."
        )

    if len(set(feature_columns)) != len(feature_columns):
        raise RuntimeError("Duplicate feature names in feature metadata.")

    print("Feature count:", len(feature_columns))
    print("Expected Friday rows:", f"{EXPECTED_ROWS:,}")
    print("Threshold source: frozen Thursday decision record")
    print("Friday threshold tuning: False")
    print("Model refitting: False")

    models = {}
    thresholds = {}
    hashes = {}

    for name, config in MODEL_CONFIG.items():
        model_path = config["file"]

        if not model_path.exists():
            raise FileNotFoundError(model_path)

        frozen_record = frozen_records[name]
        expected_hash = frozen_record["sha256"].upper()
        actual_hash = sha256_file(model_path)

        if actual_hash != expected_hash:
            raise RuntimeError(
                f"SHA256 mismatch for {name}: "
                f"expected {expected_hash}, found {actual_hash}"
            )

        if Path(frozen_record["frozen_path"]).name != model_path.name:
            raise RuntimeError(
                f"Frozen path mismatch for {name}."
            )

        threshold = float(frozen_record["threshold"])

        if not np.isfinite(threshold):
            raise RuntimeError(f"Invalid threshold for {name}.")

        model = joblib.load(model_path)

        if not hasattr(model, "decision_function"):
            raise RuntimeError(
                f"{name} does not expose decision_function()."
            )

        if not hasattr(model, "named_steps"):
            raise RuntimeError(
                f"{name} is not a saved preprocessing Pipeline."
            )

        first_step = next(iter(model.named_steps.values()))
        input_features = getattr(first_step, "n_features_in_", None)

        if input_features != len(feature_columns):
            raise RuntimeError(
                f"{name} expects {input_features} features, "
                f"but metadata provides {len(feature_columns)}."
            )

        if (
            name != "independent_one_class_svm"
            and "feature_selection" in model.named_steps
        ):
            selector = model.named_steps["feature_selection"]

            if getattr(selector, "k", None) != "all":
                raise RuntimeError(
                    f"{name} does not use feature_selection k='all'."
                )

        models[name] = model
        thresholds[name] = threshold
        hashes[name] = actual_hash

        print(
            f"SHA256 VERIFIED: {name}; "
            f"threshold={threshold:.16f}; "
            f"steps={list(model.named_steps.keys())}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    score_parts = {name: [] for name in models}
    target_parts = []
    label_parts = []

    rows_seen = 0
    required_columns = feature_columns + ["Label", "is_attack"]

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            TEST_PATH,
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

        if not (np.isfinite(X) | np.isnan(X)).all():
            raise RuntimeError("Friday data contains infinite features.")

        if not set(np.unique(y)).issubset({0, 1}):
            raise RuntimeError("Unexpected target values.")

        for name, model in models.items():
            raw_scores = model.decision_function(X).ravel()

            if name == "independent_one_class_svm":
                scores = -raw_scores
            else:
                scores = raw_scores

            if not np.isfinite(scores).all():
                raise RuntimeError(
                    f"{name} produced non-finite scores."
                )

            score_parts[name].append(scores)

        target_parts.append(y)
        label_parts.append(labels)
        rows_seen += len(chunk)

        print(
            f"Chunk {chunk_number}: {len(chunk):,} rows; "
            f"total {rows_seen:,}"
        )

    if rows_seen != EXPECTED_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_ROWS:,} rows; found {rows_seen:,}."
        )

    y_true = np.concatenate(target_parts)
    labels = np.concatenate(label_parts)

    if set(np.unique(y_true)) != {0, 1}:
        raise RuntimeError("Friday test must contain both target classes.")

    benign_count = int((y_true == 0).sum())
    attack_count = int((y_true == 1).sum())

    if not np.all(labels[y_true == 0] == "BENIGN"):
        raise RuntimeError("BENIGN label and is_attack target disagree.")

    if not np.all(labels[y_true == 1] != "BENIGN"):
        raise RuntimeError("Attack label and is_attack target disagree.")

    print("\nFriday rows:", f"{rows_seen:,}")
    print("Benign rows:", f"{benign_count:,}")
    print("Attack rows:", f"{attack_count:,}")
    print("Attack prevalence:", f"{y_true.mean():.6%}")

    result_rows = []
    family_rows = []

    for name in models:
        scores = np.concatenate(score_parts[name])
        threshold = thresholds[name]
        y_pred = (scores > threshold).astype(np.int8)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        ).ravel()

        fpr = fp / (fp + tn) if (fp + tn) else 0.0

        result = {
            "model": name,
            "threshold": threshold,
            "rows": int(len(y_true)),
            "benign_rows": benign_count,
            "attack_rows": attack_count,
            "attack_prevalence": float(y_true.mean()),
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
            "f1": float(
                f1_score(y_true, y_pred, zero_division=0)
            ),
            "false_positive_rate": float(fpr),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "score_min": float(scores.min()),
            "score_max": float(scores.max()),
            "score_mean": float(scores.mean()),
            "score_std": float(scores.std()),
        }

        result_rows.append(result)

        print(f"\n========== FRIDAY: {name} ==========")

        for key, value in result.items():
            print(f"{key}: {value}")

        for label in sorted(set(labels)):
            mask = labels == label
            family_count = int(y_true[mask].sum())

            if family_count == 0:
                continue

            detected = int((y_pred[mask] == 1).sum())

            family_rows.append({
                "model": name,
                "attack_family": label,
                "attack_rows": family_count,
                "detected_attacks": detected,
                "missed_attacks": family_count - detected,
                "attack_recall": float(detected / family_count),
            })

    results_df = pd.DataFrame(result_rows).sort_values(
        "average_precision",
        ascending=False,
    )

    family_df = pd.DataFrame(family_rows).sort_values(
        ["model", "attack_rows"],
        ascending=[True, False],
    )

    results_df.to_csv(METRICS_PATH, index=False)
    family_df.to_csv(FAMILY_PATH, index=False)

    metadata_output = {
        "experiment": "step20k_i_friday_final_evaluation",
        "test_source": str(TEST_PATH),
        "rows_evaluated": int(rows_seen),
        "benign_rows": benign_count,
        "attack_rows": attack_count,
        "attack_prevalence": float(y_true.mean()),
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "frozen_decision_record": str(DECISION_PATH),
        "frozen_model_hashes_verified": hashes,
        "frozen_thresholds": thresholds,
        "one_class_score_definition": (
            "anomaly_score = -decision_function"
        ),
        "threshold_origin": (
            "validation_derived_from_thursday_benign_only"
        ),
        "model_refit_on_friday": False,
        "preprocessing_refit_on_friday": False,
        "hyperparameter_tuning_on_friday": False,
        "threshold_adjustment_on_friday": False,
        "model_selection_using_friday": False,
        "final_test_used": True,
        "metrics_path": str(METRICS_PATH),
        "per_family_metrics_path": str(FAMILY_PATH),
    }

    with METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata_output, file, indent=2)

    print("\n========== FRIDAY FINAL MODEL RANKING ==========")

    print(
        results_df[
            [
                "model",
                "average_precision",
                "roc_auc",
                "precision",
                "recall",
                "f1",
                "false_positive_rate",
                "tn",
                "fp",
                "fn",
                "tp",
            ]
        ].to_string(index=False)
    )

    print("\n========== FRIDAY PER-FAMILY RECALL ==========")
    print(family_df.to_string(index=False))

    print("\n========== STEP 20K-I COMPLETE ==========")
    print("Metrics:", METRICS_PATH)
    print("Per-family metrics:", FAMILY_PATH)
    print("Metadata:", METADATA_PATH)


if __name__ == "__main__":
    main()
