import json
import shutil
import sqlite3
from collections import Counter
from pathlib import Path

import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]

CLEANED_DIR = (
    PROJECT / "data/interim/cicids2017/cleaned"
)

CLEANED_MANIFEST = CLEANED_DIR / "cleaned_manifest.csv"

DATABASE = (
    PROJECT / "data/manifests/cicids2017/duplicate_index.sqlite"
)

OUTPUT_DIR = (
    PROJECT / "data/processed/cicids2017/splits"
)

STAGING_DIR = (
    PROJECT / "data/processed/cicids2017/splits_export_staging"
)

CHUNK_SIZE = 100_000

EXPECTED_COUNTS = {
    "train": 1_651_649,
    "validation": 438_802,
    "test": 703_245,
    "excluded_duplicate_overlap": 37_047,
}

EXPECTED_LABEL_COUNTS = {
    "train": {
        "BENIGN": 1_385_142,
        "DoS GoldenEye": 10_293,
        "DoS Hulk": 231_073,
        "DoS Slowhttptest": 5_499,
        "DoS slowloris": 5_796,
        "FTP-Patator": 7_938,
        "Heartbleed": 11,
        "SSH-Patator": 5_897,
    },
    "validation": {
        "BENIGN": 436_586,
        "Infiltration": 36,
        "Web Attack \uFFFD Brute Force": 1_507,
        "Web Attack \uFFFD Sql Injection": 21,
        "Web Attack \uFFFD XSS": 652,
    },
    "test": {
        "BENIGN": 414_322,
        "Bot": 1_966,
        "DDoS": 128_027,
        "PortScan": 158_930,
    },
}

SPLITS_TO_EXPORT = ("train", "validation", "test")


def main():

    print("\n========== CIC-IDS2017 SPLIT EXPORT ==========")

    if not DATABASE.exists():
        raise FileNotFoundError(DATABASE)

    if not CLEANED_MANIFEST.exists():
        raise FileNotFoundError(CLEANED_MANIFEST)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_DIR}\n"
            "Do not overwrite existing datasets."
        )

    if STAGING_DIR.exists():
        raise FileExistsError(
            f"Staging directory already exists: {STAGING_DIR}\n"
            "Inspect it before proceeding."
        )

    manifest = pd.read_csv(
        CLEANED_MANIFEST,
        encoding="utf-8-sig"
    )

    if len(manifest) != 8:
        raise ValueError(
            f"Expected 8 cleaned source files, got {len(manifest)}"
        )

    STAGING_DIR.mkdir(parents=True)

    counts = Counter()
    label_counts = {
        split: Counter()
        for split in EXPECTED_COUNTS
    }

    total_processed = 0

    try:

        with sqlite3.connect(DATABASE) as conn:

            for source in manifest.itertuples(index=False):

                filename = str(source.processed_file)
                expected_rows = int(source.rows)

                csv_path = CLEANED_DIR / filename

                if not csv_path.exists():
                    raise FileNotFoundError(csv_path)

                print(f"\nProcessing: {filename}")
                print(f"Expected rows: {expected_rows:,}")

                cursor = conn.execute(
                    """
                    SELECT
                        row_number,
                        label,
                        is_attack,
                        split
                    FROM split_manifest
                    WHERE source_file = ?
                    ORDER BY row_number
                    """,
                    (filename,)
                )

                file_rows = 0

                reader = pd.read_csv(
                    csv_path,
                    encoding="utf-8-sig",
                    chunksize=CHUNK_SIZE,
                    low_memory=False
                )

                for chunk in reader:

                    chunk_size = len(chunk)

                    decisions = cursor.fetchmany(chunk_size)

                    if len(decisions) != chunk_size:
                        raise RuntimeError(
                            f"Decision count mismatch in {filename}"
                        )

                    start_row = file_rows + 1

                    actual_row_numbers = [
                        int(item[0]) for item in decisions
                    ]

                    expected_row_numbers = list(
                        range(start_row, start_row + chunk_size)
                    )

                    if actual_row_numbers != expected_row_numbers:
                        raise RuntimeError(
                            f"Row-number mismatch in {filename}, "
                            f"starting at row {start_row}"
                        )

                    expected_labels = [
                        str(item[1]) for item in decisions
                    ]

                    expected_targets = [
                        int(item[2]) for item in decisions
                    ]

                    assigned_splits = [
                        str(item[3]) for item in decisions
                    ]

                    actual_labels = (
                        chunk["Label"].astype(str).tolist()
                    )

                    actual_targets = (
                        pd.to_numeric(
                            chunk["is_attack"],
                            errors="raise"
                        ).astype(int).tolist()
                    )

                    if actual_labels != expected_labels:
                        raise RuntimeError(
                            f"Label mismatch in {filename}, "
                            f"starting at row {start_row}"
                        )

                    if actual_targets != expected_targets:
                        raise RuntimeError(
                            f"Target mismatch in {filename}, "
                            f"starting at row {start_row}"
                        )

                    valid_splits = {
                        "train",
                        "validation",
                        "test",
                        "excluded_duplicate_overlap",
                    }

                    if not set(assigned_splits).issubset(valid_splits):
                        raise RuntimeError(
                            f"Unexpected split value in {filename}"
                        )

                    split_series = pd.Series(
                        assigned_splits,
                        index=chunk.index
                    )

                    for split in EXPECTED_COUNTS:

                        mask = split_series.eq(split)

                        selected = chunk.loc[mask]

                        if selected.empty:
                            continue

                        counts[split] += len(selected)

                        label_counts[split].update(
                            selected["Label"].astype(str).tolist()
                        )

                        if split not in SPLITS_TO_EXPORT:
                            continue

                        output_file = (
                            STAGING_DIR / f"{split}.csv"
                        )

                        selected.to_csv(
                            output_file,
                            index=False,
                            mode="a",
                            header=not output_file.exists(),
                            encoding="utf-8"
                        )

                    file_rows += chunk_size
                    total_processed += chunk_size

                if file_rows != expected_rows:
                    raise RuntimeError(
                        f"Source row count mismatch for {filename}: "
                        f"{file_rows:,} vs {expected_rows:,}"
                    )

                if cursor.fetchone() is not None:
                    raise RuntimeError(
                        f"Extra SQLite decisions found for {filename}"
                    )

                print(f"Verified and processed: {file_rows:,}")

        print("\n========== PARTITION VERIFICATION ==========")

        for split, expected in EXPECTED_COUNTS.items():

            actual = counts[split]

            status = "PASS" if actual == expected else "FAIL"

            print(
                f"{split}: {actual:,} / {expected:,} "
                f"[{status}]"
            )

            if actual != expected:
                raise RuntimeError(
                    f"Partition count mismatch: {split}"
                )

        if total_processed != 2_830_743:
            raise RuntimeError(
                f"Total processed mismatch: {total_processed:,}"
            )

        print("\n========== LABEL DISTRIBUTION CHECK ==========")

        for split, expected_labels in EXPECTED_LABEL_COUNTS.items():

            for label, expected_count in expected_labels.items():

                actual_count = label_counts[split][label]

                status = (
                    "PASS"
                    if actual_count == expected_count
                    else "FAIL"
                )

                print(
                    f"{split} | {label}: "
                    f"{actual_count:,} / {expected_count:,} "
                    f"[{status}]"
                )

                if actual_count != expected_count:
                    raise RuntimeError(
                        f"Label count mismatch: {split}, {label}"
                    )

        report = {
            "dataset": "CIC-IDS2017",
            "method": "duplicate-aware frozen split manifest",
            "total_processed": total_processed,
            "chunk_size": CHUNK_SIZE,
            "partitions": {
                split: {
                    "rows": counts[split],
                    "labels": dict(label_counts[split]),
                }
                for split in EXPECTED_COUNTS
            },
            "exported_files": [
                f"{split}.csv"
                for split in SPLITS_TO_EXPORT
            ],
            "row_number_verified": True,
            "labels_verified": True,
            "targets_verified": True,
        }

        report_path = STAGING_DIR / "export_report.json"

        report_path.write_text(
            json.dumps(report, indent=4),
            encoding="utf-8"
        )

        OUTPUT_DIR.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        STAGING_DIR.rename(OUTPUT_DIR)

        print("\n========== EXPORT SUCCESS ==========")
        print(f"Output directory: {OUTPUT_DIR}")

        for split in SPLITS_TO_EXPORT:
            path = OUTPUT_DIR / f"{split}.csv"
            print(
                f"{split}.csv: "
                f"{path.stat().st_size / (1024 ** 2):.2f} MB"
            )

        print("\nAll partition, label, row-number, and target checks passed.")

    except Exception:

        print(
            "\nEXPORT FAILED. "
            "Staging files have been retained for inspection."
        )

        raise


if __name__ == "__main__":
    main()
