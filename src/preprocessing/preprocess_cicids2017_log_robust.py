"""
Step 20J — Experiment 2: Raw-Feature Signed Log1p + Robust Scaling (Internal Only).

Methodological design:
  1. Reads ORIGINAL cleaned train.csv (NOT already-scaled matrices).
  2. Selects internal_train and internal_validation rows using existing frozen
     row-index manifests (strictly ordered, non-overlapping).
  3. Pass 1 (internal_train ONLY): computes raw feature medians (for any NaN
     imputation), applies signed log1p: x' = sign(x) * log1p(|x|), then fits
     median, Q1, Q3, and IQR = Q3 - Q1 (fallback scale = 1.0 when IQR == 0).
  4. Pass 2: transforms both internal_train and internal_validation using those
     EXACT internal_train-only statistics, saving to:
        data/processed/cicids2017/log_robust_internal/
  5. Refuses to overwrite existing outputs. Leaves baseline, internal_validation,
     external_internal_fit, Thursday validation, and Friday test untouched.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = ROOT / "data/processed/cicids2017/splits"
SOURCE_CSV = SPLIT_DIR / "train.csv"
SOURCE_METADATA = ROOT / "data/processed/cicids2017/model_matrices/preprocessing_metadata.json"
INDEX_DIR = ROOT / "data/manifests/cicids2017/internal_validation"

OUTPUT = ROOT / "data/processed/cicids2017/log_robust_internal"
STAGING = ROOT / "data/processed/cicids2017/log_robust_internal_staging"

CHUNK_SIZE = 25_000
EXPECTED_SOURCE_ROWS = 1_651_649
EXPECTED_TRAIN_ROWS = 1_403_902
EXPECTED_VALIDATION_ROWS = 247_747
EXPECTED_FEATURES = 67

EXPECTED_TARGETS = {
    "internal_train": {0: 1_177_371, 1: 226_531},
    "internal_validation": {0: 207_771, 1: 39_976},
}


def signed_log1p(x: np.ndarray) -> np.ndarray:
    """Elementwise sign(x) * log(1 + |x|). Preserves 0, sign, ordering, and -1 sentinel."""
    return np.sign(x) * np.log1p(np.abs(x))


def load_and_verify_indices() -> tuple[np.ndarray, np.ndarray]:
    train_idx = np.fromfile(INDEX_DIR / "internal_train_rows.int64", dtype=np.int64)
    val_idx = np.fromfile(INDEX_DIR / "internal_validation_rows.int64", dtype=np.int64)

    if len(train_idx) != EXPECTED_TRAIN_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_TRAIN_ROWS} train indices, got {len(train_idx)}")
    if len(val_idx) != EXPECTED_VALIDATION_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_VALIDATION_ROWS} val indices, got {len(val_idx)}")
    if not np.all(np.diff(train_idx) > 0) or not np.all(np.diff(val_idx) > 0):
        raise RuntimeError("Index arrays must be strictly increasing.")
    if train_idx[0] < 0 or val_idx[0] < 0:
        raise RuntimeError("Negative index encountered.")
    if train_idx[-1] >= EXPECTED_SOURCE_ROWS or val_idx[-1] >= EXPECTED_SOURCE_ROWS:
        raise RuntimeError("Index exceeds source row count.")
    if np.intersect1d(train_idx, val_idx).size != 0:
        raise RuntimeError("Overlap detected between train and validation indices.")
    return train_idx, val_idx


def main() -> None:
    t0 = time.time()
    print("\n========== STEP 20J: RAW SIGNED LOG1P + ROBUST SCALING ==========")

    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT}")
    if STAGING.exists():
        raise FileExistsError(f"Refusing to overwrite existing staging dir: {STAGING}")
    if not SOURCE_CSV.exists():
        raise FileNotFoundError(SOURCE_CSV)
    if not SOURCE_METADATA.exists():
        raise FileNotFoundError(SOURCE_METADATA)

    source_meta = json.loads(SOURCE_METADATA.read_text(encoding="utf-8"))
    feature_names: list[str] = source_meta["feature_names"]
    if len(feature_names) != EXPECTED_FEATURES:
        raise RuntimeError(f"Expected {EXPECTED_FEATURES} features, got {len(feature_names)}")

    print("1. Loading and verifying internal row-index manifests...")
    train_indices, val_indices = load_and_verify_indices()
    print(f"   internal_train      : {len(train_indices):,}")
    print(f"   internal_validation : {len(val_indices):,}")

    STAGING.mkdir(parents=True)
    # Temporary raw internal_train buffer in staging to compute exact quantiles cleanly
    raw_train_buf = np.memmap(
        STAGING / "_tmp_raw_internal_train.dat",
        dtype=np.float32,
        mode="w+",
        shape=(EXPECTED_TRAIN_ROWS, EXPECTED_FEATURES),
    )

    train_X = np.memmap(
        STAGING / "internal_train_X.dat",
        dtype=np.float32,
        mode="w+",
        shape=(EXPECTED_TRAIN_ROWS, EXPECTED_FEATURES),
    )
    train_y = np.memmap(
        STAGING / "internal_train_y.dat",
        dtype=np.uint8,
        mode="w+",
        shape=(EXPECTED_TRAIN_ROWS,),
    )
    val_X = np.memmap(
        STAGING / "internal_validation_X.dat",
        dtype=np.float32,
        mode="w+",
        shape=(EXPECTED_VALIDATION_ROWS, EXPECTED_FEATURES),
    )
    val_y = np.memmap(
        STAGING / "internal_validation_y.dat",
        dtype=np.uint8,
        mode="w+",
        shape=(EXPECTED_VALIDATION_ROWS,),
    )

    usecols = feature_names + ["is_attack"]
    print("\n2. Pass 1: Reading ORIGINAL cleaned train.csv (extracting internal_train & internal_validation)...")
    # We stage raw internal_validation temporarily too so we only read train.csv ONCE!
    raw_val_buf = np.memmap(
        STAGING / "_tmp_raw_internal_val.dat",
        dtype=np.float32,
        mode="w+",
        shape=(EXPECTED_VALIDATION_ROWS, EXPECTED_FEATURES),
    )

    train_written = 0
    val_written = 0
    source_offset = 0
    train_targets = {0: 0, 1: 0}
    val_targets = {0: 0, 1: 0}

    for chunk in pd.read_csv(
        SOURCE_CSV,
        usecols=usecols,
        encoding="utf-8",
        chunksize=CHUNK_SIZE,
        low_memory=False,
    ):
        chunk_rows = len(chunk)
        source_end = source_offset + chunk_rows
        if source_end > EXPECTED_SOURCE_ROWS:
            raise RuntimeError("Source CSV contains more rows than expected.")

        target = chunk["is_attack"].to_numpy(dtype=np.uint8)
        if not np.isin(target, [0, 1]).all():
            raise RuntimeError("Invalid target value encountered.")

        features = chunk[feature_names].to_numpy(dtype=np.float32, copy=True)
        if np.isinf(features).any():
            raise RuntimeError("Infinite feature value encountered in cleaned train.csv.")

        t_left = np.searchsorted(train_indices, source_offset, side="left")
        t_right = np.searchsorted(train_indices, source_end, side="left")
        if t_right > t_left:
            loc = train_indices[t_left:t_right] - source_offset
            n = len(loc)
            raw_train_buf[train_written : train_written + n] = features[loc]
            ty = target[loc]
            train_y[train_written : train_written + n] = ty
            train_targets[0] += int(np.sum(ty == 0))
            train_targets[1] += int(np.sum(ty == 1))
            train_written += n

        v_left = np.searchsorted(val_indices, source_offset, side="left")
        v_right = np.searchsorted(val_indices, source_end, side="left")
        if v_right > v_left:
            loc = val_indices[v_left:v_right] - source_offset
            n = len(loc)
            raw_val_buf[val_written : val_written + n] = features[loc]
            vy = target[loc]
            val_y[val_written : val_written + n] = vy
            val_targets[0] += int(np.sum(vy == 0))
            val_targets[1] += int(np.sum(vy == 1))
            val_written += n

        source_offset = source_end
        if source_offset % 400_000 == 0 or source_offset == EXPECTED_SOURCE_ROWS:
            print(f"   Read {source_offset:,}/{EXPECTED_SOURCE_ROWS:,} rows")

    if train_written != EXPECTED_TRAIN_ROWS or val_written != EXPECTED_VALIDATION_ROWS:
        raise RuntimeError(f"Row mismatch: train={train_written}, val={val_written}")
    if train_targets != EXPECTED_TARGETS["internal_train"]:
        raise RuntimeError(f"Train target mismatch: {train_targets}")
    if val_targets != EXPECTED_TARGETS["internal_validation"]:
        raise RuntimeError(f"Val target mismatch: {val_targets}")

    raw_train_buf.flush()
    raw_val_buf.flush()
    train_y.flush()
    val_y.flush()

    print("\n3. Fitting raw-median imputation + signed log1p + RobustScaler STRICTLY on internal_train...")
    training_stats: dict[str, dict[str, float]] = {}
    zero_iqr_features: list[str] = []
    raw_medians = np.empty(EXPECTED_FEATURES, dtype=np.float64)
    log_medians = np.empty(EXPECTED_FEATURES, dtype=np.float64)
    log_scales = np.empty(EXPECTED_FEATURES, dtype=np.float64)
    total_train_nans = 0

    for j, fname in enumerate(feature_names):
        col = np.asarray(raw_train_buf[:, j], dtype=np.float64)
        nan_mask = np.isnan(col)
        n_nan = int(nan_mask.sum())
        total_train_nans += n_nan
        if n_nan > 0:
            r_med = float(np.nanmedian(col))
            col[nan_mask] = r_med
        else:
            r_med = float(np.median(col))
        raw_medians[j] = r_med

        # Signed log1p directly on RAW feature values
        col_log = signed_log1p(col)
        q1, med, q3 = np.quantile(col_log, [0.25, 0.5, 0.75])
        iqr = float(q3 - q1)
        scale = iqr if iqr > 0.0 else 1.0
        if iqr == 0.0:
            zero_iqr_features.append(fname)

        log_medians[j] = float(med)
        log_scales[j] = float(scale)

        training_stats[fname] = {
            "raw_median_for_nan": r_med,
            "raw_nan_count_train": n_nan,
            "log_median": float(med),
            "log_q1": float(q1),
            "log_q3": float(q3),
            "log_iqr": iqr,
            "log_scale_used": float(scale),
        }

        # Transform internal_train column immediately
        train_X[:, j] = ((col_log - med) / scale).astype(np.float32)

    train_X.flush()
    print(f"   Total NaNs imputed in internal_train: {total_train_nans}")
    print(f"   Zero-IQR features (fallback scale=1.0): {len(zero_iqr_features)}")

    print("\n4. Transforming internal_validation using internal_train statistics ONLY...")
    total_val_nans = 0
    for j in range(EXPECTED_FEATURES):
        col = np.asarray(raw_val_buf[:, j], dtype=np.float64)
        nan_mask = np.isnan(col)
        n_nan = int(nan_mask.sum())
        total_val_nans += n_nan
        if n_nan > 0:
            col[nan_mask] = raw_medians[j]
        col_log = signed_log1p(col)
        val_X[:, j] = ((col_log - log_medians[j]) / log_scales[j]).astype(np.float32)

    val_X.flush()
    print(f"   Total NaNs imputed in internal_validation: {total_val_nans}")

    # Quick finiteness & magnitude diagnostics
    tr_sample = np.asarray(train_X[:200_000])
    va_sample = np.asarray(val_X)
    if not np.isfinite(tr_sample).all() or not np.isfinite(va_sample).all():
        raise RuntimeError("Non-finite values detected in transformed matrices!")

    diag = {
        "train_sample_200k": {
            "min": float(tr_sample.min()),
            "max": float(tr_sample.max()),
            "p99": float(np.percentile(tr_sample, 99)),
            "p99_9": float(np.percentile(tr_sample, 99.9)),
            "abs_gt_100_ratio": float((np.abs(tr_sample) > 100).mean()),
        },
        "internal_validation_full": {
            "min": float(va_sample.min()),
            "max": float(va_sample.max()),
            "p99": float(np.percentile(va_sample, 99)),
            "p99_9": float(np.percentile(va_sample, 99.9)),
            "abs_gt_100_ratio": float((np.abs(va_sample) > 100).mean()),
        },
    }

    # Release temp raw buffers and delete them
    del raw_train_buf, raw_val_buf, train_X, train_y, val_X, val_y
    gc.collect()
    (STAGING / "_tmp_raw_internal_train.dat").unlink()
    (STAGING / "_tmp_raw_internal_val.dat").unlink()

    metadata = {
        "dataset": "CIC-IDS2017",
        "experiment": "step_20j_log_robust_internal",
        "source_csv": str(SOURCE_CSV.relative_to(ROOT)),
        "source_was_already_scaled": False,
        "method": "Raw-feature signed log1p followed by internal_train-only median/IQR scaling",
        "formula": "x' = sign(x) * log(1 + |x|); z = (x' - median_train(x')) / IQR_train(x') [fallback 1.0 if IQR==0]",
        "dtype": "float32",
        "feature_count": EXPECTED_FEATURES,
        "feature_names": feature_names,
        "removed_training_constant_features": source_meta.get("removed_training_constant_features", []),
        "fit_scope": {
            "partition": "internal_train",
            "rows": EXPECTED_TRAIN_ROWS,
            "internal_validation_used_for_fitting": False,
            "external_validation_used_for_fitting": False,
            "test_used_for_fitting": False,
        },
        "zero_iqr_features_count": len(zero_iqr_features),
        "zero_iqr_features": zero_iqr_features,
        "total_nans_imputed": {
            "internal_train": total_train_nans,
            "internal_validation": total_val_nans,
        },
        "magnitude_diagnostics": diag,
        "training_statistics": training_stats,
        "splits": {
            "internal_train": {
                "rows": EXPECTED_TRAIN_ROWS,
                "negative": train_targets[0],
                "positive": train_targets[1],
                "X_file": "internal_train_X.dat",
                "y_file": "internal_train_y.dat",
            },
            "internal_validation": {
                "rows": EXPECTED_VALIDATION_ROWS,
                "negative": val_targets[0],
                "positive": val_targets[1],
                "X_file": "internal_validation_X.dat",
                "y_file": "internal_validation_y.dat",
            },
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    (STAGING / "preprocessing_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    STAGING.rename(OUTPUT)

    print("\n========== STEP 20J PREPROCESSING COMPLETED ==========")
    print(f"Output directory : {OUTPUT}")
    print(f"Train sample range: [{diag['train_sample_200k']['min']:.3f}, {diag['train_sample_200k']['max']:.3f}]  (p99.9={diag['train_sample_200k']['p99_9']:.3f})")
    print(f"Val full range    : [{diag['internal_validation_full']['min']:.3f}, {diag['internal_validation_full']['max']:.3f}]  (p99.9={diag['internal_validation_full']['p99_9']:.3f})")
    print(f"Abs > 100 ratio   : {diag['internal_validation_full']['abs_gt_100_ratio']:.6f}")
    print(f"Elapsed           : {metadata['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
