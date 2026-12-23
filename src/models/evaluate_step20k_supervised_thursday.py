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

SPLIT_PATH = ROOT / "data/processed/cicids2017/splits/validation.csv"

OC_METADATA_PATH = (
    ROOT / "experiments/step20k_one_class_svm"
    / "one_class_svm_metadata.json"
)

SUPERVISED_METADATA = [
    ROOT / "experiments/step20k_grouped_cv"
    / "step20k_supervised_cv_metadata.json",
    ROOT / "experiments/step20k_kernel_fair"
    / "kernel_fair_metadata.json",
]

CANDIDATES = {
    "linear_svm": (
        ROOT / "artifacts/models/step20k_grouped_cv"
        / "linear_svm_cv_candidate.joblib"
    ),
    "linear_kernel_svc": (
        ROOT / "artifacts/models/step20k_kernel_fair"
        / "linear_kernel_svc_candidate.joblib"
    ),
    "polynomial_kernel_svc": (
        ROOT / "artifacts/models/step20k_kernel_fair"
        / "polynomial_kernel_svc_candidate.joblib"
    ),
    "rbf_kernel_svc": (
        ROOT / "artifacts/models/step20k_kernel_fair"
        / "rbf_kernel_svc_candidate.joblib"
    ),
}

OUTPUT_DIR = ROOT / "experiments/step20k_supervised_thursday"
METRICS_PATH = OUTPUT_DIR / "thursday_supervised_metrics.csv"
FAMILY_PATH = OUTPUT_DIR / "thursday_supervised_per_family.csv"
METADATA_PATH = OUTPUT_DIR / "thursday_supervised_evaluation_metadata.json"

CHUNK_SIZE = 50000
EXPECTED_ROWS = 438802


def signed_log1p(X):
    X = np.asarray(X, dtype=np.float64)
    return np.sign(X) * np.log1p(np.abs(X))


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_optional_feature_columns(metadata):
    columns = metadata.get("feature_columns")
    if columns is None:
        return None
    return list(columns)


def main():
    print("\n========== STEP 20K-F2: SUPERVISED THURSDAY EVALUATION ==========")

    required_files = [
        SPLIT_PATH,
        OC_METADATA_PATH,
        *SUPERVISED_METADATA,
        *CANDIDATES.values(),
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(path)

    for path in (METRICS_PATH, FAMILY_PATH, METADATA_PATH):
        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing output: {path}"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    oc_metadata = load_json(OC_METADATA_PATH)
    feature_columns = list(oc_metadata["feature_columns"])

    if len(feature_columns) != 69:
        raise RuntimeError(
            f"Expected 69 features; metadata contains {len(feature_columns)}."
        )

    if len(set(feature_columns)) != len(feature_columns):
        raise RuntimeError("Duplicate feature names in feature metadata.")

    if oc_metadata.get("external_thursday_used") is not False:
        raise RuntimeError("One-Class metadata does not confirm Thursday isolation.")

    for path in SUPERVISED_METADATA:
        metadata = load_json(path)

        if metadata.get("external_validation_used") is not False:
            raise RuntimeError(
                f"External validation isolation flag is not false: {path}"
            )

        if metadata.get("friday_test_used") is not False:
            raise RuntimeError(
                f"Friday isolation flag is not false: {path}"
            )

        declared_columns = get_optional_feature_columns(metadata)

        if declared_columns is not None and declared_columns != feature_columns:
            raise RuntimeError(
                f"Feature order differs between {path} and One-Class metadata."
            )

    print("Feature count:", len(feature_columns))
    print("Feature order source: saved Step 20K experiment metadata")
    print("Thursday refitting: False")
    print("Friday test used: False")

    models = {}

    for name, path in CANDIDATES.items():
        model = joblib.load(path)

        if not hasattr(model, "decision_function"):
            raise RuntimeError(
                f"{name} does not expose decision_function()."
            )

        if not hasattr(model, "named_steps"):
            raise RuntimeError(
                f"{name} is not the expected saved preprocessing Pipeline."
            )

        first_step = next(iter(model.named_steps.values()))
        fitted_feature_count = getattr(first_step, "n_features_in_", None)

        if fitted_feature_count != len(feature_columns):
            raise RuntimeError(
                f"{name}: expected {len(feature_columns)} input features, "
                f"found {fitted_feature_count}."
            )

        if "feature_selection" in model.named_steps:
            selector = model.named_steps["feature_selection"]
            if getattr(selector, "k", None) != "all":
                raise RuntimeError(
                    f"{name} does not use feature_selection k='all'."
                )

        models[name] = model

        print(
            f"Loaded {name}: {path.name}; "
            f"pipeline steps={list(model.named_steps.keys())}"
        )

    score_parts = {name: [] for name in models}
    target_parts = []
    label_parts = []
    rows_seen = 0

    required_columns = feature_columns + ["Label", "is_attack"]

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            SPLIT_PATH,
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
            raise RuntimeError("Thursday features contain infinity.")

        if not set(np.unique(y)).issubset({0, 1}):
            raise RuntimeError("Unexpected target values.")

        for name, model in models.items():
            scores = model.decision_function(X).ravel()

            if not np.isfinite(scores).all():
                raise RuntimeError(f"{name} produced non-finite scores.")

            score_parts[name].append(scores)

        target_parts.append(y)
        label_parts.append(labels)
        rows_seen += len(chunk)

        print(
            f"Chunk {chunk_number}: {len(chunk):,} rows "
            f"(total {rows_seen:,})"
        )

    if rows_seen != EXPECTED_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_ROWS:,} rows; found {rows_seen:,}."
        )

    y_true = np.concatenate(target_parts)
    labels = np.concatenate(label_parts)

    if set(np.unique(y_true)) != {0, 1}:
        raise RuntimeError("Thursday must contain both target classes.")

    result_rows = []
    family_rows = []

    for name in models:
        scores = np.concatenate(score_parts[name])
        y_pred = (scores > 0).astype(np.int8)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        ).ravel()

        fpr = fp / (fp + tn) if (fp + tn) else 0.0

        result = {
            "model": name,
            "rows": int(len(y_true)),
            "benign_rows": int((y_true == 0).sum()),
            "attack_rows": int((y_true == 1).sum()),
            "attack_prevalence": float(y_true.mean()),
            "average_precision": float(
                average_precision_score(y_true, scores)
            ),
            "roc_auc": float(roc_auc_score(y_true, scores)),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(
                balanced_accuracy_score(y_true, y_pred)
            ),
            "precision_at_zero": float(
                precision_score(y_true, y_pred, zero_division=0)
            ),
            "recall_at_zero": float(
                recall_score(y_true, y_pred, zero_division=0)
            ),
            "f1_at_zero": float(
                f1_score(y_true, y_pred, zero_division=0)
            ),
            "false_positive_rate_at_zero": float(fpr),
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

        print(f"\n========== {name} ==========")
        for key, value in result.items():
            print(f"{key}: {value}")

        for label in sorted(set(labels)):
            mask = labels == label
            attack_count = int(y_true[mask].sum())

            if attack_count == 0:
                continue

            detected = int((y_pred[mask] == 1).sum())

            family_rows.append({
                "model": name,
                "label": label,
                "attack_rows": attack_count,
                "detected_attacks": detected,
                "missed_attacks": attack_count - detected,
                "attack_recall": float(detected / attack_count),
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
        "experiment": "step20k_f2_supervised_thursday_external_evaluation",
        "source": str(SPLIT_PATH),
        "rows_evaluated": int(rows_seen),
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "models": {
            name: str(path)
            for name, path in CANDIDATES.items()
        },
        "model_refit_on_thursday": False,
        "preprocessing_refit_on_thursday": False,
        "hyperparameter_tuning_on_thursday": False,
        "threshold_rule": "decision_function > 0 predicts attack",
        "threshold": 0.0,
        "friday_test_used": False,
        "results_path": str(METRICS_PATH),
        "family_results_path": str(FAMILY_PATH),
    }

    with METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata_output, file, indent=2)

    print("\n========== THURSDAY MODEL RANKING ==========")
    print(
        results_df[
            [
                "model",
                "average_precision",
                "roc_auc",
                "precision_at_zero",
                "recall_at_zero",
                "f1_at_zero",
                "false_positive_rate_at_zero",
            ]
        ].to_string(index=False)
    )

    print("\n========== PER-FAMILY RECALL ==========")
    print(family_df.to_string(index=False))

    print("\n========== STEP 20K-F2 COMPLETE ==========")
    print("Metrics:", METRICS_PATH)
    print("Family metrics:", FAMILY_PATH)
    print("Metadata:", METADATA_PATH)


if __name__ == "__main__":
    main()
