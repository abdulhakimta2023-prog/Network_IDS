import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, RobustScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.svm import OneClassSVM
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

ROOT = Path.cwd()

SAMPLE_PATH = (
    ROOT / "data/processed/cicids2017/step20k_cv_sample"
    / "step20k_cv_sample.csv"
)

OUTPUT_DIR = ROOT / "experiments/step20k_one_class_svm"
MODEL_DIR = ROOT / "artifacts/models/step20k_one_class_svm"

RESULTS_PATH = OUTPUT_DIR / "one_class_svm_grouped_cv_results.csv"
METADATA_PATH = OUTPUT_DIR / "one_class_svm_metadata.json"
MODEL_PATH = MODEL_DIR / "one_class_svm_candidate.joblib"

RANDOM_STATE = 20261222
N_SPLITS = 3

NU_VALUES = [0.01, 0.05]
GAMMA_VALUES = ["scale", 0.01]

EXCLUDED_COLUMNS = {
    "Label",
    "is_attack",
    "matrix_row",
    "row_hash",
    "source_file",
    "row_number",
}


def signed_log1p(X):
    X = np.asarray(X, dtype=np.float64)
    return np.sign(X) * np.log1p(np.abs(X))


def make_pipeline(nu, gamma):
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "signed_log1p",
                FunctionTransformer(
                    signed_log1p,
                    validate=False,
                ),
            ),
            ("scaler", RobustScaler()),
            ("variance", VarianceThreshold(threshold=0.0)),
            (
                "ocsvm",
                OneClassSVM(
                    kernel="rbf",
                    nu=nu,
                    gamma=gamma,
                    cache_size=1024,
                    tol=1e-3,
                    shrinking=True,
                ),
            ),
        ]
    )


def main():
    print("\n========== STEP 20K-E1: ONE-CLASS SVM ==========")

    if not SAMPLE_PATH.exists():
        raise FileNotFoundError(SAMPLE_PATH)

    for path in (RESULTS_PATH, METADATA_PATH, MODEL_PATH):
        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing artifact: {path}"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(SAMPLE_PATH, low_memory=False)

    required = {"is_attack", "row_hash"}
    missing = required.difference(df.columns)
    if missing:
        raise RuntimeError(f"Missing required columns: {sorted(missing)}")

    feature_columns = [
        column
        for column in df.columns
        if column not in EXCLUDED_COLUMNS
    ]

    if not feature_columns:
        raise RuntimeError("No feature columns were detected.")

    X = df[feature_columns].apply(
        pd.to_numeric,
        errors="raise",
    ).to_numpy(dtype=np.float64)

    y = df["is_attack"].to_numpy(dtype=np.int8)
    groups = df["row_hash"].to_numpy()

    if not set(np.unique(y)).issubset({0, 1}):
        raise RuntimeError("Target must contain only 0 and 1.")

    if np.isnan(y).any():
        raise RuntimeError("Target contains missing values.")

    if not np.isfinite(X[~np.isnan(X)]).all():
        raise RuntimeError("Feature data contains infinity or invalid values.")

    if np.unique(y).size != 2:
        raise RuntimeError("Both benign and attack rows are required.")

    group_label_counts = (
        pd.DataFrame({"group": groups, "target": y})
        .groupby("group")["target"]
        .nunique()
    )
    if (group_label_counts > 1).any():
        raise RuntimeError("A duplicate group has conflicting target labels.")

    benign_mask = y == 0

    print(f"Rows: {len(df):,}")
    print(f"Features: {len(feature_columns)}")
    print(f"Benign rows: {int(benign_mask.sum()):,}")
    print(f"Attack rows: {int((y == 1).sum()):,}")
    print(f"Unique duplicate groups: {len(np.unique(groups)):,}")
    print("Feature NaNs:", int(np.isnan(X).sum()))

    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    fold_splits = list(cv.split(X, y, groups))

    rows = []
    best_candidate = None
    best_mean_ap = -np.inf

    for nu in NU_VALUES:
        for gamma in GAMMA_VALUES:
            fold_results = []
            print(f"\nCandidate: nu={nu}, gamma={gamma}")

            for fold_number, (train_idx, eval_idx) in enumerate(
                fold_splits,
                start=1,
            ):
                train_groups = set(groups[train_idx].tolist())
                eval_groups = set(groups[eval_idx].tolist())
                overlap = train_groups.intersection(eval_groups)

                if overlap:
                    raise RuntimeError(
                        f"Duplicate-group leakage in fold {fold_number}"
                    )

                benign_train_idx = train_idx[y[train_idx] == 0]

                if len(benign_train_idx) == 0:
                    raise RuntimeError("No benign training rows in a fold.")

                X_train_benign = X[benign_train_idx]
                X_eval = X[eval_idx]
                y_eval = y[eval_idx]

                model = make_pipeline(nu, gamma)

                start = time.perf_counter()
                model.fit(X_train_benign)
                fit_seconds = time.perf_counter() - start

                decision = model.decision_function(X_eval).ravel()
                anomaly_score = -decision
                predicted_attack = (decision < 0).astype(np.int8)

                ap = average_precision_score(y_eval, anomaly_score)
                auc = roc_auc_score(y_eval, anomaly_score)

                tn, fp, fn, tp = confusion_matrix(
                    y_eval,
                    predicted_attack,
                    labels=[0, 1],
                ).ravel()

                precision = precision_score(
                    y_eval, predicted_attack, zero_division=0
                )
                recall = recall_score(
                    y_eval, predicted_attack, zero_division=0
                )
                f1 = f1_score(
                    y_eval, predicted_attack, zero_division=0
                )
                fpr = fp / (fp + tn) if (fp + tn) else 0.0

                result = {
                    "nu": nu,
                    "gamma": str(gamma),
                    "fold": fold_number,
                    "train_benign_rows": int(len(benign_train_idx)),
                    "evaluation_rows": int(len(eval_idx)),
                    "evaluation_benign_rows": int((y_eval == 0).sum()),
                    "evaluation_attack_rows": int((y_eval == 1).sum()),
                    "average_precision": float(ap),
                    "roc_auc": float(auc),
                    "precision_at_zero": float(precision),
                    "recall_at_zero": float(recall),
                    "f1_at_zero": float(f1),
                    "false_positive_rate_at_zero": float(fpr),
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "tp": int(tp),
                    "fit_seconds": float(fit_seconds),
                    "duplicate_group_overlap": 0,
                }

                rows.append(result)
                fold_results.append(result)

                print(
                    f"  Fold {fold_number}: "
                    f"AP={ap:.6f}, ROC-AUC={auc:.6f}, "
                    f"F1@0={f1:.6f}, FPR@0={fpr:.6f}, "
                    f"fit={fit_seconds:.2f}s, "
                    f"benign_train={len(benign_train_idx):,}"
                )

            mean_ap = float(
                np.mean([item["average_precision"] for item in fold_results])
            )
            std_ap = float(
                np.std(
                    [item["average_precision"] for item in fold_results],
                    ddof=0,
                )
            )

            print(f"  Mean grouped CV AP: {mean_ap:.6f} +/- {std_ap:.6f}")

            if mean_ap > best_mean_ap:
                best_mean_ap = mean_ap
                best_candidate = {
                    "nu": nu,
                    "gamma": gamma,
                    "mean_average_precision": mean_ap,
                    "std_average_precision": std_ap,
                }

    results_df = pd.DataFrame(rows)
    results_df.to_csv(RESULTS_PATH, index=False)

    if best_candidate is None:
        raise RuntimeError("No One-Class SVM candidate completed.")

    print("\n========== FINAL CANDIDATE REFIT ==========")
    print("Best candidate:", best_candidate)

    final_model = make_pipeline(
        best_candidate["nu"],
        best_candidate["gamma"],
    )

    final_model.fit(X[benign_mask])
    joblib.dump(final_model, MODEL_PATH)

    metadata = {
        "experiment": "step20k_e_independent_one_class_svm",
        "dataset": "CIC-IDS2017",
        "sample_path": str(SAMPLE_PATH),
        "sample_rows": int(len(df)),
        "feature_count": int(len(feature_columns)),
        "feature_columns": feature_columns,
        "benign_training_rows_for_final_candidate": int(benign_mask.sum()),
        "attack_rows_used_for_fitting": 0,
        "supervised_feature_selection_used": False,
        "preprocessing": [
            "SimpleImputer(strategy=median)",
            "signed_log1p",
            "RobustScaler",
            "VarianceThreshold",
        ],
        "model": "OneClassSVM(kernel=rbf)",
        "cv": "StratifiedGroupKFold",
        "cv_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "duplicate_group_overlap_per_fold": 0,
        "candidate_nu_values": NU_VALUES,
        "candidate_gamma_values": GAMMA_VALUES,
        "selection_metric": "mean grouped cross-validation average precision",
        "best_candidate": best_candidate,
        "threshold_metrics": (
            "decision_function < 0 predicts anomaly; "
            "reported as diagnostic only"
        ),
        "external_thursday_used": False,
        "friday_test_used": False,
        "final_model_fit_scope": (
            "all benign rows in the 14,300-row internal training sample"
        ),
        "results_path": str(RESULTS_PATH),
        "model_path": str(MODEL_PATH),
    }

    with METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("\n========== STEP 20K-E1 COMPLETE ==========")
    print("Results:", RESULTS_PATH)
    print("Metadata:", METADATA_PATH)
    print("Model:", MODEL_PATH)
    print("Best grouped CV AP:", f"{best_mean_ap:.6f}")


if __name__ == "__main__":
    main()
