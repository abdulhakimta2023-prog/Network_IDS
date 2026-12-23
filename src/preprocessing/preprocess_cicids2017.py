import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("data/processed/cicids2017")
SPLIT_DIR = ROOT / "splits"
OUTPUT = ROOT / "model_matrices"
STAGING = ROOT / "model_matrices_staging"

CHUNK_SIZE = 25_000

EXPECTED_ROWS = {
    "train": 1_651_649,
    "validation": 438_802,
    "test": 703_245,
}

DROP_FEATURES = {
    "Fwd URG Flags",
    "CWE Flag Count",
}

SPLITS = ("train", "validation", "test")


def main():
    print("\n========== STEP 17D: PREPROCESSING ==========")

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    if STAGING.exists():
        raise FileExistsError(
            f"Staging directory already exists: {STAGING}. "
            "Inspect it before continuing."
        )

    header = pd.read_csv(
        SPLIT_DIR / "train.csv",
        nrows=0,
        encoding="utf-8",
    )

    all_columns = list(header.columns)

    feature_names = [
        col for col in all_columns
        if col not in {"Label", "is_attack"}
        and col not in DROP_FEATURES
    ]

    if len(feature_names) != 67:
        raise RuntimeError(
            f"Expected 67 features, found {len(feature_names)}"
        )

    print("Selected features:", len(feature_names))
    print("Removed constant features:", sorted(DROP_FEATURES))

    STAGING.mkdir(parents=True)

    arrays = {}

    # -------------------------------------------------
    # Phase 1: Export raw feature matrices and targets.
    # -------------------------------------------------

    print("\n========== PHASE 1: CREATE DISK-BACKED MATRICES ==========")

    usecols = feature_names + ["is_attack"]

    for split in SPLITS:
        source = SPLIT_DIR / f"{split}.csv"
        rows_expected = EXPECTED_ROWS[split]

        X_path = STAGING / f"{split}_X.dat"
        y_path = STAGING / f"{split}_y.dat"

        X = np.memmap(
            X_path,
            dtype=np.float32,
            mode="w+",
            shape=(rows_expected, len(feature_names)),
        )

        y = np.memmap(
            y_path,
            dtype=np.uint8,
            mode="w+",
            shape=(rows_expected,),
        )

        offset = 0

        print(f"\nReading {split}...")

        for chunk in pd.read_csv(
            source,
            usecols=usecols,
            encoding="utf-8",
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ):
            count = len(chunk)
            end = offset + count

            if end > rows_expected:
                raise RuntimeError(
                    f"{split}: more rows than expected."
                )

            target = chunk["is_attack"].to_numpy(
                dtype=np.uint8
            )

            if not np.isin(target, [0, 1]).all():
                raise RuntimeError(
                    f"{split}: invalid target values."
                )

            matrix = chunk[feature_names].to_numpy(
                dtype=np.float32,
                copy=True,
            )

            if np.isinf(matrix).any():
                raise RuntimeError(
                    f"{split}: infinite feature value found."
                )

            X[offset:end] = matrix
            y[offset:end] = target

            offset = end

            print(
                f"\r{split}: {offset:,}/{rows_expected:,}",
                end="",
                flush=True,
            )

        print()

        if offset != rows_expected:
            raise RuntimeError(
                f"{split}: expected {rows_expected:,}, "
                f"received {offset:,}."
            )

        X.flush()
        y.flush()

        arrays[split] = {"X": X, "y": y}

        print(
            f"{split} matrix created: "
            f"{X.shape}, dtype={X.dtype}"
        )

    # -------------------------------------------------
    # Phase 2: Calculate exact training-only statistics.
    # -------------------------------------------------

    print("\n========== PHASE 2: TRAINING STATISTICS ==========")

    train_X = arrays["train"]["X"]

    medians = np.zeros(len(feature_names), dtype=np.float64)
    q1_values = np.zeros(len(feature_names), dtype=np.float64)
    q3_values = np.zeros(len(feature_names), dtype=np.float64)

    for j, feature in enumerate(feature_names):
        column = np.asarray(train_X[:, j])

        q1, median, q3 = np.nanpercentile(
            column,
            [25, 50, 75],
        )

        if not np.isfinite([q1, median, q3]).all():
            raise RuntimeError(
                f"Invalid training statistics: {feature}"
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

    # Match RobustScaler's handling of zero/nearly-zero scales.
    constant_scale = (
        scales < 10 * np.finfo(np.float64).eps
    )
    scales[constant_scale] = 1.0

    print(
        "\nFeatures with zero/nearly-zero IQR:",
        int(constant_scale.sum()),
    )

    # -------------------------------------------------
    # Phase 3: Impute and scale all splits.
    # -------------------------------------------------

    print("\n========== PHASE 3: IMPUTE AND SCALE ==========")

    for split in SPLITS:
        X = arrays[split]["X"]
        rows = X.shape[0]

        print(f"\nTransforming {split}...")

        for start in range(0, rows, CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, rows)

            block = np.array(
                X[start:end],
                dtype=np.float32,
                copy=True,
            )

            for j in range(len(feature_names)):
                missing = np.isnan(block[:, j])

                if missing.any():
                    block[missing, j] = np.float32(medians[j])

                block[:, j] = (
                    block[:, j] - np.float32(medians[j])
                ) / np.float32(scales[j])

            if not np.isfinite(block).all():
                raise RuntimeError(
                    f"{split}: invalid values after scaling."
                )

            X[start:end] = block

            print(
                f"\r{split}: {end:,}/{rows:,}",
                end="",
                flush=True,
            )

        X.flush()
        print("\nScaling verified: finite values only.")

    # -------------------------------------------------
    # Phase 4: Save metadata and verify outputs.
    # -------------------------------------------------

    print("\n========== PHASE 4: SAVE METADATA ==========")

    metadata = {
        "dataset": "CIC-IDS2017",
        "method": "Training-only median imputation and RobustScaler-equivalent scaling",
        "scaling_formula": "(x - training_median) / training_IQR",
        "dtype": "float32",
        "chunk_size": CHUNK_SIZE,
        "feature_count": len(feature_names),
        "removed_training_constant_features": sorted(DROP_FEATURES),
        "feature_names": feature_names,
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
            if constant_scale[j]
        ],
        "splits": {
            split: {
                "rows": EXPECTED_ROWS[split],
                "positive": int(arrays[split]["y"].sum()),
                "negative": int(
                    len(arrays[split]["y"])
                    - arrays[split]["y"].sum()
                ),
                "X_file": f"{split}_X.dat",
                "y_file": f"{split}_y.dat",
            }
            for split in SPLITS
        },
        "test_used_for_fitting": False,
        "validation_used_for_fitting": False,
    }

    with (STAGING / "preprocessing_metadata.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=2)

    for split in SPLITS:
        arrays[split]["X"].flush()
        arrays[split]["y"].flush()

    # Close mappings before renaming the staging directory.
    for split in SPLITS:
        del arrays[split]["X"]
        del arrays[split]["y"]

    del arrays
    del train_X

    import gc
    gc.collect()

    STAGING.rename(OUTPUT)

    print("\n========== STEP 17D SUCCESS ==========")
    print("Output directory:", OUTPUT)
    print("Feature count:", len(feature_names))

    for split, details in metadata["splits"].items():
        print(
            f"{split}: rows={details['rows']:,}, "
            f"benign={details['negative']:,}, "
            f"attack={details['positive']:,}"
        )

    print("\nPreprocessing metadata saved.")
    print("Original CSV files were not modified.")


if __name__ == "__main__":
    main()
