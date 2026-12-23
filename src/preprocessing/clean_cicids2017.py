from pathlib import Path
from collections import Counter
import json
import os

import numpy as np
import pandas as pd


PROJECT_DIR = Path.cwd()

INPUT_DIR = (
    PROJECT_DIR
    / "data/raw/cicids2017/extracted/MachineLearningCVE"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "data/interim/cicids2017/cleaned"
)

CHUNK_SIZE = 100_000
EXPECTED_ROWS = 2_830_743

NEGATIVE_FEATURES = [
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Min",
    "Fwd Header Length",
    "Bwd Header Length",
    "min_seg_size_forward",
]

RATE_FEATURES = [
    "Flow Bytes/s",
    "Flow Packets/s",
]

CONSTANT_FEATURES = [
    "Bwd PSH Flags",
    "Bwd URG Flags",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
]

DUPLICATE_FEATURES = [
    "Fwd Header Length.1",
]

DROP_FEATURES = CONSTANT_FEATURES + DUPLICATE_FEATURES


def main():

    if not INPUT_DIR.exists():
        raise FileNotFoundError(INPUT_DIR)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    source_files = sorted(INPUT_DIR.glob("*.csv"))

    if len(source_files) != 8:
        raise RuntimeError(
            f"Expected 8 source CSV files, found {len(source_files)}"
        )

    total_rows = 0
    total_affected_rows = 0
    total_negative_cells = 0
    total_nonfinite_rate_cells = 0

    total_missing_after = Counter()
    total_label_counts = Counter()
    file_manifest = []

    print("=" * 80)
    print("CIC-IDS2017 CLEANING PIPELINE")
    print("=" * 80)

    for source_file in source_files:

        print("\nProcessing:", source_file.name)

        output_file = (
            OUTPUT_DIR
            / f"{source_file.stem}_cleaned.csv"
        )

        temporary_file = Path(str(output_file) + ".tmp")

        if temporary_file.exists():
            temporary_file.unlink()

        file_rows = 0
        file_affected_rows = 0
        file_negative_cells = 0
        file_nonfinite_rate_cells = 0
        file_label_counts = Counter()
        file_missing_after = Counter()

        first_chunk = True

        reader = pd.read_csv(
            source_file,
            encoding="utf-8-sig",
            skipinitialspace=True,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        )

        try:

            for chunk in reader:

                chunk.columns = [
                    str(column).strip()
                    for column in chunk.columns
                ]

                if "Label" not in chunk.columns:
                    raise ValueError(
                        f"Label column missing in {source_file.name}"
                    )

                for column in DROP_FEATURES + NEGATIVE_FEATURES:
                    if column not in chunk.columns:
                        raise ValueError(
                            f"Expected column missing: {column}"
                        )

                # Verify the previously audited constant columns.
                for column in CONSTANT_FEATURES:
                    if not pd.to_numeric(
                        chunk[column], errors="coerce"
                    ).eq(0).all():
                        raise ValueError(
                            f"Constant-feature verification failed: {column}"
                        )

                # Verify the exact duplicate feature.
                if not pd.to_numeric(
                    chunk["Fwd Header Length"], errors="coerce"
                ).equals(
                    pd.to_numeric(
                        chunk["Fwd Header Length.1"],
                        errors="coerce"
                    )
                ):
                    raise ValueError(
                        "Fwd Header Length duplicate verification failed"
                    )

                labels = chunk["Label"].astype(str).str.strip()

                negative_row_mask = np.zeros(
                    len(chunk), dtype=bool
                )

                nonfinite_rate_row_mask = np.zeros(
                    len(chunk), dtype=bool
                )

                # Repair physically non-negative measurements.
                for column in NEGATIVE_FEATURES:

                    values = pd.to_numeric(
                        chunk[column], errors="coerce"
                    )

                    negative_mask = values.lt(0)

                    negative_row_mask |= (
                        negative_mask.to_numpy()
                    )

                    file_negative_cells += int(
                        negative_mask.sum()
                    )

                    chunk[column] = values.mask(
                        negative_mask,
                        np.nan
                    )

                # Replace infinite values in rate features.
                for column in RATE_FEATURES:

                    values = pd.to_numeric(
                        chunk[column], errors="coerce"
                    )

                    values_array = values.to_numpy(
                        dtype=np.float64
                    )

                    nonfinite_mask = ~np.isfinite(
                        values_array
                    )

                    nonfinite_rate_row_mask |= (
                        nonfinite_mask
                    )

                    file_nonfinite_rate_cells += int(
                        nonfinite_mask.sum()
                    )

                    chunk[column] = values.where(
                        np.isfinite(values_array),
                        np.nan
                    )

                affected_mask = (
                    negative_row_mask
                    | nonfinite_rate_row_mask
                )

                file_affected_rows += int(
                    affected_mask.sum()
                )

                # Binary classification target.
                chunk["Label"] = labels
                chunk["is_attack"] = (
                    labels.ne("BENIGN").astype("int8")
                )

                file_label_counts.update(
                    labels.value_counts().to_dict()
                )

                # Remove constant and duplicate features.
                chunk.drop(
                    columns=DROP_FEATURES,
                    inplace=True
                )

                # Record missing values after cleaning.
                missing_counts = chunk.isna().sum()

                file_missing_after.update(
                    {
                        column: int(count)
                        for column, count
                        in missing_counts.items()
                        if count > 0
                    }
                )

                # Write incrementally to avoid loading the full dataset.
                chunk.to_csv(
                    temporary_file,
                    index=False,
                    mode="w" if first_chunk else "a",
                    header=first_chunk,
                    encoding="utf-8-sig",
                )

                first_chunk = False
                file_rows += len(chunk)

            if first_chunk:
                raise RuntimeError(
                    f"No data processed in {source_file.name}"
                )

            # Publish the completed file only after processing succeeds.
            os.replace(
                temporary_file,
                output_file
            )

        except Exception:
            if temporary_file.exists():
                temporary_file.unlink()
            raise

        total_rows += file_rows
        total_affected_rows += file_affected_rows
        total_negative_cells += file_negative_cells
        total_nonfinite_rate_cells += file_nonfinite_rate_cells

        total_label_counts.update(file_label_counts)
        total_missing_after.update(file_missing_after)

        file_manifest.append(
            {
                "source_file": source_file.name,
                "processed_file": output_file.name,
                "rows": file_rows,
                "affected_rows": file_affected_rows,
                "negative_cells_replaced": file_negative_cells,
                "nonfinite_rate_cells": file_nonfinite_rate_cells,
                "label_counts": dict(file_label_counts),
            }
        )

        print("  Rows:", f"{file_rows:,}")
        print("  Affected rows:", f"{file_affected_rows:,}")
        print("  Negative cells replaced:", f"{file_negative_cells:,}")
        print(
            "  Non-finite rate cells:",
            f"{file_nonfinite_rate_cells:,}"
        )
        print("  Output:", output_file.name)

    if total_rows != EXPECTED_ROWS:
        raise RuntimeError(
            f"Row-count mismatch: expected {EXPECTED_ROWS:,}, "
            f"processed {total_rows:,}"
        )

    report = {
        "dataset": "CIC-IDS2017",
        "total_rows": total_rows,
        "total_affected_rows": total_affected_rows,
        "affected_percentage": (
            total_affected_rows / total_rows * 100
        ),
        "negative_cells_replaced": total_negative_cells,
        "nonfinite_rate_cells": total_nonfinite_rate_cells,
        "removed_features": DROP_FEATURES,
        "remaining_numeric_candidate_features": 69,
        "target_columns": [
            "Label",
            "is_attack",
        ],
        "binary_mapping": {
            "BENIGN": 0,
            "all_other_labels": 1,
        },
        "label_counts": dict(total_label_counts),
        "missing_values_after_cleaning": dict(total_missing_after),
        "files": file_manifest,
    }

    report_path = OUTPUT_DIR / "cleaning_report.json"

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    manifest_path = OUTPUT_DIR / "cleaned_manifest.csv"

    pd.DataFrame(file_manifest).drop(
        columns=["label_counts"]
    ).to_csv(
        manifest_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 80)
    print("CLEANING COMPLETED")
    print("=" * 80)

    print("Total rows:", f"{total_rows:,}")
    print("Affected rows:", f"{total_affected_rows:,}")
    print(
        "Affected percentage:",
        f"{total_affected_rows / total_rows * 100:.6f}%"
    )
    print("Negative cells replaced:", f"{total_negative_cells:,}")
    print("Non-finite rate cells:", f"{total_nonfinite_rate_cells:,}")
    print("Remaining candidate features: 69")
    print("Processed files:", len(file_manifest))
    print("Output directory:", OUTPUT_DIR)
    print("Report:", report_path)
    print("Manifest:", manifest_path)


if __name__ == "__main__":
    main()
