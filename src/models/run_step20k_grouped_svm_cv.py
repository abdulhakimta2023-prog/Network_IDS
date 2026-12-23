import gc
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.svm import LinearSVC, SVC


ROOT = Path.cwd()

SAMPLE_PATH = (
    ROOT
    / "data/processed/cicids2017/step20k_cv_sample/"
      "step20k_cv_sample.csv"
)

OUTPUT_DIR = ROOT / "experiments/step20k_grouped_cv"
MODEL_DIR = ROOT / "artifacts/models/step20k_grouped_cv"

SEED = 20261222
N_SPLITS = 3
N_JOBS = 1

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def signed_log1p(X):
    X = np.asarray(X, dtype=np.float64)
    return np.sign(X) * np.log1p(np.abs(X))


def make_pipeline(classifier):
    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "signed_log1p",
            FunctionTransformer(
                signed_log1p,
                validate=False
            )
        ),
        (
            "robust_scaler",
            RobustScaler(
                with_centering=True,
                with_scaling=True,
                quantile_range=(25.0, 75.0)
            )
        ),
        (
            "variance_filter",
            VarianceThreshold(threshold=0.0)
        ),
        (
            "feature_selection",
            SelectKBest(score_func=f_classif)
        ),
        (
            "classifier",
            classifier
        )
    ])


def main():
    print("\n========== STEP 20K-D: GROUPED SVM CROSS-VALIDATION ==========")

    if not SAMPLE_PATH.exists():
        raise FileNotFoundError(SAMPLE_PATH)

    results_path = OUTPUT_DIR / "step20k_supervised_cv_results.csv"
    metadata_path = OUTPUT_DIR / "step20k_supervised_cv_metadata.json"

    if results_path.exists() or metadata_path.exists():
        raise FileExistsError(
            "Step 20K-D results already exist. "
            "No existing results will be overwritten."
        )

    print("\nLoading group-aware sample...")

    df = pd.read_csv(
        SAMPLE_PATH,
        dtype={"row_hash": "uint64"}
    )

    required = {
        "matrix_row",
        "row_hash",
        "is_attack",
        "Label"
    }

    missing = required - set(df.columns)

    if missing:
        raise RuntimeError(f"Missing columns: {sorted(missing)}")

    feature_columns = [
        c for c in df.columns
        if c not in {
            "matrix_row",
            "row_hash",
            "Label",
            "is_attack"
        }
    ]

    X = df[feature_columns].to_numpy(dtype=np.float64)
    y = df["is_attack"].to_numpy(dtype=np.int8)
    groups = df["row_hash"].to_numpy(dtype=np.uint64)

    if not np.isfinite(X[~np.isnan(X)]).all():
        raise RuntimeError("Unexpected infinite feature values.")

    if not set(np.unique(y)).issubset({0, 1}):
        raise RuntimeError("Unexpected target labels.")

    group_label_counts = (
        df.groupby("row_hash")["is_attack"].nunique()
    )

    if (group_label_counts > 1).any():
        raise RuntimeError("Conflicting labels within duplicate groups.")

    print("Rows:", len(df))
    print("Features:", len(feature_columns))
    print("Unique groups:", len(np.unique(groups)))
    print("Benign:", int((y == 0).sum()))
    print("Attacks:", int((y == 1).sum()))

    print("\nCreating StratifiedGroupKFold splits...")

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED
    )

    cv_splits = list(splitter.split(X, y, groups))

    fold_metadata = []

    for fold_number, (train_idx, val_idx) in enumerate(
        cv_splits,
        start=1
    ):
        train_groups = set(groups[train_idx].tolist())
        val_groups = set(groups[val_idx].tolist())

        overlap = train_groups.intersection(val_groups)

        if overlap:
            raise RuntimeError(
                f"Fold {fold_number} has {len(overlap)} "
                "duplicate groups crossing partitions."
            )

        fold_info = {
            "fold": fold_number,
            "train_rows": int(len(train_idx)),
            "validation_rows": int(len(val_idx)),
            "train_attack_count": int(y[train_idx].sum()),
            "validation_attack_count": int(y[val_idx].sum()),
            "train_groups": int(len(train_groups)),
            "validation_groups": int(len(val_groups)),
            "group_overlap": 0
        }

        fold_metadata.append(fold_info)

        print(
            f"Fold {fold_number}: "
            f"train={len(train_idx):,}, "
            f"validation={len(val_idx):,}, "
            f"validation attacks={y[val_idx].sum():,}, "
            f"group overlap=0"
        )

    model_specs = [
        {
            "name": "linear_svm",
            "classifier": LinearSVC(
                class_weight="balanced",
                max_iter=20000,
                dual="auto",
                random_state=SEED
            ),
            "parameters": {
                "feature_selection__k": [30, "all"],
                "classifier__C": [0.1, 1.0, 5.0]
            }
        },
        {
            "name": "polynomial_svm",
            "classifier": SVC(
                kernel="poly",
                class_weight="balanced",
                cache_size=1024,
                probability=False
            ),
            "parameters": {
                "feature_selection__k": [30],
                "classifier__C": [1.0, 5.0],
                "classifier__degree": [2, 3],
                "classifier__gamma": ["scale"],
                "classifier__coef0": [1.0]
            }
        },
        {
            "name": "rbf_svm",
            "classifier": SVC(
                kernel="rbf",
                class_weight="balanced",
                cache_size=1024,
                probability=False
            ),
            "parameters": {
                "feature_selection__k": [30],
                "classifier__C": [1.0, 5.0],
                "classifier__gamma": ["scale", 0.01]
            }
        }
    ]

    result_rows = []
    best_models = {}

    for spec in model_specs:
        name = spec["name"]

        print("\n----------------------------------------")
        print("Training:", name)
        print("----------------------------------------")

        pipeline = make_pipeline(spec["classifier"])

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=spec["parameters"],
            scoring="average_precision",
            cv=cv_splits,
            refit=True,
            n_jobs=N_JOBS,
            pre_dispatch=1,
            verbose=2,
            return_train_score=False,
            error_score="raise"
        )

        search.fit(X, y)

        print("\nBest parameters:", search.best_params_)
        print("Best grouped CV AP:", search.best_score_)

        model_path = MODEL_DIR / f"{name}_cv_candidate.joblib"

        joblib.dump(search.best_estimator_, model_path)

        best_models[name] = {
            "best_average_precision": float(search.best_score_),
            "best_parameters": search.best_params_,
            "model_path": str(model_path.relative_to(ROOT))
        }

        for index, params in enumerate(search.cv_results_["params"]):
            result_rows.append({
                "model": name,
                "candidate": index + 1,
                "mean_cv_average_precision": float(
                    search.cv_results_["mean_test_score"][index]
                ),
                "std_cv_average_precision": float(
                    search.cv_results_["std_test_score"][index]
                ),
                "rank": int(search.cv_results_["rank_test_score"][index]),
                "parameters": str(params)
            })

        del search, pipeline
        gc.collect()

    results = pd.DataFrame(result_rows)
    results.to_csv(results_path, index=False)

    summary = {
        "experiment": "step_20k_leakage_free_grouped_supervised_svm",
        "seed": SEED,
        "cv_method": "StratifiedGroupKFold",
        "folds": N_SPLITS,
        "scoring": "average_precision",
        "sample_rows": int(len(df)),
        "sample_features": int(len(feature_columns)),
        "sample_groups": int(len(np.unique(groups))),
        "class_counts": {
            "benign": int((y == 0).sum()),
            "attack": int((y == 1).sum())
        },
        "class_prevalence": float(y.mean()),
        "preprocessing": [
            "SimpleImputer(strategy=median)",
            "signed_log1p",
            "RobustScaler",
            "VarianceThreshold",
            "SelectKBest(f_classif)"
        ],
        "folds_detail": fold_metadata,
        "models": best_models,
        "external_validation_used": False,
        "friday_test_used": False,
        "model_selection_data": "internal_train group-aware sample only",
        "note": (
            "Saved models are CV candidate models fitted on the complete "
            "14,300-row sample after hyperparameter selection. "
            "They are not final production models."
        )
    }

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n========== STEP 20K-D FINAL SUMMARY ==========")

    for name, details in best_models.items():
        print(
            name,
            "best CV AP:",
            round(details["best_average_precision"], 6)
        )

    print("\nResults:", results_path)
    print("Metadata:", metadata_path)
    print("Models:", MODEL_DIR)

    print("\nSTEP 20K-D COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
