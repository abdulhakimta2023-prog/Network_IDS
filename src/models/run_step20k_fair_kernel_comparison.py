import gc
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler
from sklearn.svm import SVC


ROOT = Path.cwd()

SAMPLE = (
    ROOT / "data/processed/cicids2017/step20k_cv_sample/"
    "step20k_cv_sample.csv"
)

OUTPUT = ROOT / "experiments/step20k_kernel_fair"
MODELS = ROOT / "artifacts/models/step20k_kernel_fair"

SEED = 20261222
N_SPLITS = 3


def signed_log1p(X):
    X = np.asarray(X, dtype=np.float64)
    return np.sign(X) * np.log1p(np.abs(X))


def make_pipeline(kernel):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("signed_log1p", FunctionTransformer(
            signed_log1p, validate=False
        )),
        ("robust_scaler", RobustScaler(
            quantile_range=(25.0, 75.0)
        )),
        ("variance_filter", VarianceThreshold()),
        ("feature_selection", SelectKBest(f_classif)),
        ("classifier", SVC(
            kernel=kernel,
            class_weight="balanced",
            cache_size=1024
        ))
    ])


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    results_path = OUTPUT / "kernel_fair_comparison.csv"
    metadata_path = OUTPUT / "kernel_fair_metadata.json"

    if results_path.exists() or metadata_path.exists():
        raise FileExistsError(
            "D2 outputs already exist. Nothing overwritten."
        )

    df = pd.read_csv(SAMPLE, dtype={"row_hash": "uint64"})

    excluded = {"matrix_row", "row_hash", "Label", "is_attack"}
    features = [c for c in df.columns if c not in excluded]

    X = df[features].to_numpy(dtype=np.float64)
    y = df["is_attack"].to_numpy(dtype=np.int8)
    groups = df["row_hash"].to_numpy(dtype=np.uint64)

    if df.groupby("row_hash")["is_attack"].nunique().max() != 1:
        raise RuntimeError("Conflicting labels within duplicate groups.")

    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED
    )

    splits = list(cv.split(X, y, groups))

    for number, (train_idx, val_idx) in enumerate(splits, 1):
        overlap = (
            set(groups[train_idx])
            & set(groups[val_idx])
        )
        if overlap:
            raise RuntimeError(f"Fold {number} has group overlap.")

    print("Rows:", len(df))
    print("Features:", len(features))
    print("Groups:", len(np.unique(groups)))
    print("Group-aware folds verified.")

    specifications = [
        {
            "name": "linear_kernel_svc",
            "kernel": "linear",
            "params": {
                "feature_selection__k": [30, "all"],
                "classifier__C": [1.0, 5.0]
            }
        },
        {
            "name": "polynomial_kernel_svc",
            "kernel": "poly",
            "params": {
                "feature_selection__k": [30, "all"],
                "classifier__C": [1.0, 5.0],
                "classifier__degree": [3],
                "classifier__gamma": ["scale"],
                "classifier__coef0": [1.0]
            }
        },
        {
            "name": "rbf_kernel_svc",
            "kernel": "rbf",
            "params": {
                "feature_selection__k": [30, "all"],
                "classifier__C": [1.0, 5.0],
                "classifier__gamma": ["scale", 0.01]
            }
        }
    ]

    all_results = []
    best_models = {}

    for spec in specifications:
        name = spec["name"]

        print("\n==========", name, "==========")

        search = GridSearchCV(
            estimator=make_pipeline(spec["kernel"]),
            param_grid=spec["params"],
            scoring="average_precision",
            cv=splits,
            refit=True,
            n_jobs=1,
            pre_dispatch=1,
            verbose=2,
            error_score="raise",
            return_train_score=False
        )

        search.fit(X, y)

        print("Best parameters:", search.best_params_)
        print("Best grouped CV AP:", search.best_score_)

        model_path = MODELS / f"{name}_candidate.joblib"
        joblib.dump(search.best_estimator_, model_path)

        best_models[name] = {
            "best_average_precision": float(search.best_score_),
            "best_parameters": search.best_params_,
            "model_path": str(model_path.relative_to(ROOT))
        }

        for i, params in enumerate(search.cv_results_["params"]):
            all_results.append({
                "model": name,
                "candidate": i + 1,
                "mean_cv_ap": float(
                    search.cv_results_["mean_test_score"][i]
                ),
                "std_cv_ap": float(
                    search.cv_results_["std_test_score"][i]
                ),
                "rank": int(
                    search.cv_results_["rank_test_score"][i]
                ),
                "parameters": str(params)
            })

        del search
        gc.collect()

    pd.DataFrame(all_results).to_csv(
        results_path, index=False
    )

    metadata = {
        "experiment": "step20k_d2_fair_svc_kernel_comparison",
        "seed": SEED,
        "cv": "StratifiedGroupKFold",
        "folds": N_SPLITS,
        "scoring": "average_precision",
        "rows": len(df),
        "features": len(features),
        "groups": int(len(np.unique(groups))),
        "class_counts": {
            "benign": int((y == 0).sum()),
            "attack": int((y == 1).sum())
        },
        "preprocessing": [
            "SimpleImputer",
            "signed_log1p",
            "RobustScaler",
            "VarianceThreshold",
            "SelectKBest"
        ],
        "models": best_models,
        "external_validation_used": False,
        "friday_test_used": False
    }

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n========== STEP 20K-D2 SUMMARY ==========")

    for name, result in best_models.items():
        print(name, round(result["best_average_precision"], 6))

    print("Results:", results_path)
    print("Metadata:", metadata_path)
    print("\nSTEP 20K-D2 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
