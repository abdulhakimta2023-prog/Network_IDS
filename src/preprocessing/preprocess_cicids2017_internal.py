import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()

SPLIT_DIR = (
    ROOT / "data/processed/cicids2017/splits"
)

SOURCE_METADATA = (
    ROOT
    / "data/processed/cicids2017/model_matrices/preprocessing_metadata.json"
)

INDEX_DIR = (
    ROOT / "data/manifests/cicids2017/internal_validation"
)

OUTPUT = (
    ROOT / "data/processed/cicids2017/internal_validation"
)

STAGING = (
    ROOT / "data/processed/cicids2017/internal_validation_staging"
)

SCRIPT = (
    ROOT / "src/preprocessing/preprocess_cicids2017_internal.py"
)

CHUNK_SIZE = 25_000

EXPECTED_SOURCE_ROWS = 1_651_649
EXPECTED_TRAIN_ROWS = 1_403_902
EXPECTED_VALIDATION_ROWS = 247_747

EXPECTED_TARGETS = {
    "internal_train": {
        0: 1_177_371,
        1: 226_531,
    },
    "internal_validation": {
        0: 207_771,
        1: 39_976,
    },
}

DROP_FEATURES = {
    "CWE Flag Count",
    "Fwd URG Flags",
}


def main():

    print("\n========== STEP 18L: INTERNAL PREPROCESSING ==========")

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists. Inspect before replacing: {OUTPUT}"
        )

    if STAGING.exists():
        raise FileExistsError(
            f"Staging already exists. Inspect before continuing: {STAGING}"
        )

    if not SOURCE_METADATA.exists():
        raise FileNotFoundError(SOURCE_METADATA)

    if not SCRIPT.exists():
        raise FileNotFoundError(SCRIPT)

    source_csv = SPLIT_DIR / "train.csv"

    train_index_path = (
        INDEX_DIR / "internal_train_rows.int64"
    )

    validation_index_path = (
        INDEX_DIR / "internal_validation_rows.int64"
    )

    for path in (
        source_csv,
        train_index_path,
        validation_index_path,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    with SOURCE_METADATA.open("r", encoding="utf-8") as f:
        source_metadata = json.load(f)

    feature_names = source_metadata["feature_names"]

    if len(feature_names) != 67:
        raise RuntimeError("Expected exactly 67 features.")

    if set(source_metadata["removed_training_constant_features"]) != DROP_FEATURES:
        raise RuntimeError("Unexpected removed-feature metadata.")

    print("\n1. Loading and verifying row indices...")

    train_indices = np.fromfile(
        train_index_path,
        dtype=np.int64,
    )

    validation_indices = np.fromfile(
        validation_index_path,
        dtype=np.int64,
    )

    if len(train_indices) != EXPECTED_TRAIN_ROWS:
        raise RuntimeError("Internal training index count mismatch.")

    if len(validation_indices) != EXPECTED_VALIDATION_ROWS:
        raise RuntimeError("Internal validation index count mismatch.")

    if not np.all(np.diff(train_indices) > 0):
        raise RuntimeError("Training indices are not strictly increasing.")

    if not np.all(np.diff(validation_indices) > 0):
        raise RuntimeError("Validation indices are not strictly increasing.")

    if train_indices[0] < 0 or validation_indices[0] < 0:
        raise RuntimeError("Negative row index found.")

    if train_indices[-1] >= EXPECTED_SOURCE_ROWS:
        raise RuntimeError("Training index exceeds source row count.")

    if validation_indices[-1] >= EXPECTED_SOURCE_ROWS:
        raise RuntimeError("Validation index exceeds source row count.")

    if np.intersect1d(
        train_indices,
        validation_indices,
    ).size:
        raise RuntimeError("Index overlap detected.")

    print("Training indices:", f"{len(train_indices):,}")
    print("Validation indices:", f"{len(validation_indices):,}")
    print("Both index arrays are ordered and non-overlapping.")

    print("\n2. Creating staging matrices...")

    STAGING.mkdir(parents=True)

    train_X = np.memmap(
        STAGING / "internal_train_X.dat",
        dtype=np.float32,
        mode="w+",
        shape=(EXPECTED_TRAIN_ROWS, len(feature_names)),
    )

    train_y = np.memmap(
        STAGING / "internal_train_y.dat",
        dtype=np.uint8,
        mode="w+",
        shape=(EXPECTED_TRAIN_ROWS,),
    )

    validation_X = np.memmap(
        STAGING / "internal_validation_X.dat",
        dtype=np.float32,
        mode="w+",
        shape=(EXPECTED_VALIDATION_ROWS, len(feature_names)),
    )

    validation_y = np.memmap(
        STAGING / "internal_validation_y.dat",
        dtype=np.uint8,
        mode="w+",
        shape=(EXPECTED_VALIDATION_ROWS,),
    )

    train_targets = {0: 0, 1: 0}
    validation_targets = {0: 0, 1: 0}

    train_written = 0
    validation_written = 0
    source_offset = 0

    usecols = feature_names + ["is_attack"]

    print("\n3. Reading original train.csv in chunks...")

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            source_csv,
            usecols=usecols,
            encoding="utf-8",
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ),
        start=1,
    ):

        chunk_rows = len(chunk)
        source_end = source_offset + chunk_rows

        if source_end > EXPECTED_SOURCE_ROWS:
            raise RuntimeError("Source contains too many rows.")

        # Find internal-training indices belonging to this chunk.
        train_left = np.searchsorted(
            train_indices,
            source_offset,
            side="left",
        )

        train_right = np.searchsorted(
            train_indices,
            source_end,
            side="left",
        )

        # Find internal-validation indices belonging to this chunk.
        validation_left = np.searchsorted(
            validation_indices,
            source_offset,
            side="left",
        )

        validation_right = np.searchsorted(
            validation_indices,
            source_end,
            side="left",
        )

        target = chunk["is_attack"].to_numpy(
            dtype=np.uint8,
        )

        if not np.isin(target, [0, 1]).all():
            raise RuntimeError("Invalid target value encountered.")

        # Convert this chunk to the same precision used originally.
        features = chunk[feature_names].to_numpy(
            dtype=np.float32,
            copy=True,
        )

        if np.isinf(features).any():
            raise RuntimeError("Infinite feature value encountered.")

        # Internal training rows.
        if train_right > train_left:

            selected_indices = train_indices[
                train_left:train_right
            ]

            local_positions = (
                selected_indices - source_offset
            )

            destination_start = train_written
            destination_end = (
                destination_start + len(local_positions)
            )

            train_X[destination_start:destination_end] = (
                features[local_positions]
            )

            selected_targets = target[local_positions]

            train_y[destination_start:destination_end] = (
                selected_targets
            )

            train_targets[0] += int(
                np.count_nonzero(selected_targets == 0)
            )

            train_targets[1] += int(
                np.count_nonzero(selected_targets == 1)
            )

            train_written = destination_end

        # Internal validation rows.
        if validation_right > validation_left:

            selected_indices = validation_indices[
                validation_left:validation_right
            ]

            local_positions = (
                selected_indices - source_offset
            )

            destination_start = validation_written
            destination_end = (
                destination_start + len(local_positions)
            )

            validation_X[
                destination_start:destination_end
            ] = features[local_positions]

            selected_targets = target[local_positions]

            validation_y[
                destination_start:destination_end
            ] = selected_targets

            validation_targets[0] += int(
                np.count_nonzero(selected_targets == 0)
            )

            validation_targets[1] += int(
                np.count_nonzero(selected_targets == 1)
            )

            validation_written = destination_end

        source_offset = source_end

        if chunk_number % 5 == 0:
            print(
                f"\rSource rows: {source_offset:,}/"
                f"{EXPECTED_SOURCE_ROWS:,} | "
                f"Train: {train_written:,} | "
                f"Validation: {validation_written:,}",
                end="",
                flush=True,
            )

    print()

    print("\n4. Verifying extracted matrices...")

    if source_offset != EXPECTED_SOURCE_ROWS:
        raise RuntimeError("Source row count mismatch.")

    if train_written != EXPECTED_TRAIN_ROWS:
        raise RuntimeError("Internal training extraction mismatch.")

    if validation_written != EXPECTED_VALIDATION_ROWS:
        raise RuntimeError("Internal validation extraction mismatch.")

    if train_targets != EXPECTED_TARGETS["internal_train"]:
        raise RuntimeError(
            f"Training target mismatch: {train_targets}"
        )

    if validation_targets != EXPECTED_TARGETS["internal_validation"]:
        raise RuntimeError(
            f"Validation target mismatch: {validation_targets}"
        )

    print("Source rows:", f"{source_offset:,}")
    print("Internal training rows:", f"{train_written:,}")
    print("Internal validation rows:", f"{validation_written:,}")
    print("Training targets:", train_targets)
    print("Validation targets:", validation_targets)

    print("\n5. Fitting statistics on internal training only...")

    medians = np.zeros(len(feature_names), dtype=np.float64)
    q1_values = np.zeros(len(feature_names), dtype=np.float64)
    q3_values = np.zeros(len(feature_names), dtype=np.float64)

    for j, feature in enumerate(feature_names):

        # One feature column at a time to limit memory usage.
        column = np.asarray(train_X[:, j])

        q1, median, q3 = np.nanpercentile(
            column,
            [25, 50, 75],
        )

        if not np.isfinite([q1, median, q3]).all():
            raise RuntimeError(
                f"Invalid statistics for feature: {feature}"
            )

        medians[j] = median
        q1_values[j] = q1
        q3_values[j] = q3

        print(
            f"{j + 1:02d}/67 {feature}: "
            f"median={median:.6g}, "
            f"IQR={q3 - q1:.6g}"
        )

    scales = q3_values - q1_values

    zero_scale = (
        scales < 10 * np.finfo(np.float64).eps
    )

    scales[zero_scale] = 1.0

    print(
        "\nZero/nearly-zero IQR features:",
        int(zero_scale.sum()),
    )

    print("\n6. Applying training-only imputation and scaling...")

    arrays = {
        "internal_train": train_X,
        "internal_validation": validation_X,
    }

    for split_name, matrix in arrays.items():

        total_rows = matrix.shape[0]

        print(f"\nTransforming {split_name}...")

        for start in range(0, total_rows, CHUNK_SIZE):

            end = min(start + CHUNK_SIZE, total_rows)

            block = np.array(
                matrix[start:end],
                dtype=np.float32,
                copy=True,
            )

            for j in range(len(feature_names)):

                missing = np.isnan(block[:, j])

                if missing.any():
                    block[missing, j] = np.float32(
                        medians[j]
                    )

                block[:, j] = (
                    block[:, j] - np.float32(medians[j])
                ) / np.float32(scales[j])

            if not np.isfinite(block).all():
                raise RuntimeError(
                    f"Non-finite scaled values in {split_name}."
                )

            matrix[start:end] = block

            print(
                f"\r{split_name}: {end:,}/{total_rows:,}",
                end="",
                flush=True,
            )

        matrix.flush()
        print("\nFinite-value verification passed.")

    print("\n7. Saving preprocessing metadata...")

    metadata = {
        "dataset": "CIC-IDS2017",
        "experiment": "group_aware_internal_validation",
        "method": (
            "Internal-training-only median imputation "
            "and RobustScaler-equivalent scaling"
        ),
        "scaling_formula": "(x - internal_train_median) / internal_train_IQR",
        "dtype": "float32",
        "chunk_size": CHUNK_SIZE,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "removed_training_constant_features": sorted(DROP_FEATURES),
        "fit_scope": {
            "partition": "internal_train",
            "rows": EXPECTED_TRAIN_ROWS,
            "internal_validation_used_for_fitting": False,
            "external_validation_used_for_fitting": False,
            "test_used_for_fitting": False,
        },
        "training_statistics": {
            feature: {
                "median": float(medians[j]),
                "q1": float(q1_values[j]),
                "q3": float(q3_values[j]),
                "scale": float(scales[j]),
            }
            for j, feature in enumerate(feature_names)
        },
        "zero_or_near_zero_iqr_features": [
            feature_names[j]
            for j in range(len(feature_names))
            if zero_scale[j]
        ],
        "splits": {
            "internal_train": {
                "rows": EXPECTED_TRAIN_ROWS,
                "positive": train_targets[1],
                "negative": train_targets[0],
                "X_file": "internal_train_X.dat",
                "y_file": "internal_train_y.dat",
            },
            "internal_validation": {
                "rows": EXPECTED_VALIDATION_ROWS,
                "positive": validation_targets[1],
                "negative": validation_targets[0],
                "X_file": "internal_validation_X.dat",
                "y_file": "internal_validation_y.dat",
            },
        },
        "row_indices": {
            "internal_train": str(train_index_path.relative_to(ROOT)),
            "internal_validation": str(
                validation_index_path.relative_to(ROOT)
            ),
        },
    }

    with (
        STAGING / "preprocessing_metadata.json"
    ).open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n8. Closing disk-backed matrices...")

    train_X.flush()
    train_y.flush()
    validation_X.flush()
    validation_y.flush()

    del train_X
    del train_y
    del validation_X
    del validation_y
    del arrays

    gc.collect()

    print("\n9. Publishing verified output...")

    STAGING.rename(OUTPUT)

    print("\n========== STEP 18L SUCCESS ==========")

    print("Output:", OUTPUT)
    print("Features:", len(feature_names))
    print("Internal training:", f"{EXPECTED_TRAIN_ROWS:,}")
    print("Internal validation:", f"{EXPECTED_VALIDATION_ROWS:,}")
    print("Training targets:", train_targets)
    print("Validation targets:", validation_targets)
    print("Zero/nearly-zero IQR features:", int(zero_scale.sum()))

    print("\nSUCCESS: Statistics fitted only on internal training.")
    print("SUCCESS: Internal validation was not used for fitting.")
    print("SUCCESS: Both matrices contain finite scaled values.")
    print("SUCCESS: Original data and matrices were not modified.")

    print("\nSTEP 18L COMPLETE")


if __name__ == "__main__":
    main()
