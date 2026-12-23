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
    / "data/processed/cicids2017/internal_validation"
    / "preprocessing_metadata.json"
)

STAGING = (
    ROOT
    / "data/processed/cicids2017/external_internal_fit_staging"
)

OUTPUT = (
    ROOT
    / "data/processed/cicids2017/external_internal_fit"
)

CHUNK_SIZE = 25_000
DTYPE = np.float32

EXPECTED = {
    "validation": {
        "rows": 438_802,
        "benign": 436_586,
        "attack": 2_216,
        "source": "validation.csv",
    },
    "test": {
        "rows": 703_245,
        "benign": 414_322,
        "attack": 288_923,
        "source": "test.csv",
    },
}


def main():

    print("\n========== STEP 18O: EXTERNAL TRANSFORMATION ==========")

    if not SOURCE_METADATA.exists():
        raise FileNotFoundError(SOURCE_METADATA)

    if STAGING.exists():
        raise FileExistsError(
            f"Staging directory already exists: {STAGING}"
        )

    if OUTPUT.exists():
        raise FileExistsError(
            f"Final output already exists: {OUTPUT}"
        )

    with SOURCE_METADATA.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    if metadata["fit_scope"]["partition"] != "internal_train":
        raise RuntimeError("Unexpected preprocessing fit partition.")

    if metadata["fit_scope"]["rows"] != 1_403_902:
        raise RuntimeError("Unexpected fitting row count.")

    if metadata["fit_scope"]["internal_validation_used_for_fitting"]:
        raise RuntimeError("Internal validation leakage flag detected.")

    if metadata["fit_scope"]["external_validation_used_for_fitting"]:
        raise RuntimeError("External validation leakage flag detected.")

    if metadata["fit_scope"]["test_used_for_fitting"]:
        raise RuntimeError("Test leakage flag detected.")

    feature_names = metadata["feature_names"]
    statistics = metadata["training_statistics"]

    if len(feature_names) != 67:
        raise RuntimeError("Expected exactly 67 features.")

    if set(feature_names) != set(statistics):
        raise RuntimeError("Feature/statistics mismatch.")

    medians = np.array(
        [statistics[name]["median"] for name in feature_names],
        dtype=np.float64,
    )

    scales = np.array(
        [statistics[name]["scale"] for name in feature_names],
        dtype=np.float64,
    )

    if not np.isfinite(medians).all():
        raise RuntimeError("Nonfinite median in metadata.")

    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise RuntimeError("Invalid scale in metadata.")

    STAGING.mkdir(parents=True)

    output_metadata = {
        "dataset": metadata["dataset"],
        "experiment": "external_data_transformed_with_internal_train_statistics",
        "method": metadata["method"],
        "scaling_formula": metadata["scaling_formula"],
        "dtype": str(np.dtype(DTYPE)),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "statistics_source": str(
            SOURCE_METADATA.relative_to(ROOT)
        ),
        "fit_scope": {
            "partition": "internal_train",
            "rows": 1_403_902,
            "external_validation_used_for_fitting": False,
            "test_used_for_fitting": False,
        },
        "transformation": {
            "fitting_performed": False,
            "statistics_reused": True,
            "nonfinite_values_handled_as_missing": True,
            "missing_values_imputed_with_internal_train_median": True,
        },
        "splits": {},
    }

    for split_name, config in EXPECTED.items():

        print(f"\n--- Processing {split_name.upper()} ---")

        source_path = SPLIT_DIR / config["source"]

        if not source_path.exists():
            raise FileNotFoundError(source_path)

        X_path = STAGING / f"{split_name}_X.dat"
        y_path = STAGING / f"{split_name}_y.dat"

        n_rows = config["rows"]

        X_out = np.memmap(
            X_path,
            dtype=DTYPE,
            mode="w+",
            shape=(n_rows, len(feature_names)),
        )

        y_out = np.memmap(
            y_path,
            dtype=np.uint8,
            mode="w+",
            shape=(n_rows,),
        )

        rows_written = 0
        class_counts = np.zeros(2, dtype=np.int64)

        reader = pd.read_csv(
            source_path,
            usecols=feature_names + ["is_attack"],
            chunksize=CHUNK_SIZE,
            encoding="utf-8",
            low_memory=False,
        )

        for chunk_number, chunk in enumerate(reader, start=1):

            chunk = chunk[feature_names + ["is_attack"]]

            targets = pd.to_numeric(
                chunk["is_attack"],
                errors="raise",
            ).to_numpy(dtype=np.uint8)

            if not np.isin(targets, [0, 1]).all():
                raise RuntimeError("Unexpected target value.")

            raw = chunk[feature_names].to_numpy(
                dtype=np.float64,
                copy=True,
            )

            raw[~np.isfinite(raw)] = np.nan

            missing = ~np.isfinite(raw)

            if missing.any():
                row_idx, col_idx = np.where(missing)
                raw[row_idx, col_idx] = medians[col_idx]

            transformed = (raw - medians) / scales

            if not np.isfinite(transformed).all():
                raise RuntimeError(
                    f"Nonfinite transformed value in {split_name}."
                )

            end = rows_written + len(chunk)

            if end > n_rows:
                raise RuntimeError(
                    f"{split_name}: more rows than expected."
                )

            X_out[rows_written:end] = transformed.astype(DTYPE)
            y_out[rows_written:end] = targets

            class_counts += np.bincount(
                targets,
                minlength=2,
            )

            rows_written = end

            if chunk_number % 5 == 0:
                print(
                    f"  Chunks: {chunk_number} | "
                    f"Rows: {rows_written:,}/{n_rows:,}"
                )

            del raw, transformed, chunk, targets

        X_out.flush()
        y_out.flush()

        del X_out, y_out
        gc.collect()

        print("Rows written:", rows_written)
        print("Benign:", int(class_counts[0]))
        print("Attacks:", int(class_counts[1]))

        if rows_written != n_rows:
            raise RuntimeError(
                f"{split_name}: row count mismatch."
            )

        if int(class_counts[0]) != config["benign"]:
            raise RuntimeError(
                f"{split_name}: benign count mismatch."
            )

        if int(class_counts[1]) != config["attack"]:
            raise RuntimeError(
                f"{split_name}: attack count mismatch."
            )

        output_metadata["splits"][split_name] = {
            "rows": rows_written,
            "benign": int(class_counts[0]),
            "attack": int(class_counts[1]),
            "X_file": X_path.name,
            "y_file": y_path.name,
        }

        print(f"{split_name}: PASSED")

    metadata_path = STAGING / "preprocessing_metadata.json"

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(
            output_metadata,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\nAll external transformations completed.")
    print("Statistics fitted again: NO")
    print("Internal-training statistics reused: YES")
    print("Test data used for fitting: NO")
    print("Staging directory:", STAGING)

    print("\nThe staging directory is ready for independent audit.")
    print("It has NOT yet been published.")


if __name__ == "__main__":
    main()
