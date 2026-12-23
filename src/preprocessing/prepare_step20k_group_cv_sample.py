import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path.cwd()

MANIFEST_PATH = (
    ROOT / "data/manifests/cicids2017/train_row_group_manifest.csv"
)

INTERNAL_ROWS_PATH = (
    ROOT
    / "data/manifests/cicids2017/internal_validation/"
      "internal_train_rows.int64"
)

SOURCE_CSV = (
    ROOT / "data/processed/cicids2017/splits/train.csv"
)

OUTPUT_DIR = (
    ROOT / "data/processed/cicids2017/step20k_cv_sample"
)

OUTPUT_CSV = OUTPUT_DIR / "step20k_cv_sample.csv"
METADATA_PATH = OUTPUT_DIR / "step20k_cv_sample_metadata.json"

SEED = 20261222
TARGET_BENIGN_ROWS = 12_000
TARGET_ATTACK_ROWS = 2_300
CHUNK_SIZE = 50_000


def main():
    print("\n========== STEP 20K-C: GROUP-AWARE SAMPLE ==========")

    for path in [MANIFEST_PATH, INTERNAL_ROWS_PATH, SOURCE_CSV]:
        if not path.exists():
            raise FileNotFoundError(path)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT_CSV.exists() or METADATA_PATH.exists():
        raise FileExistsError(
            "Step 20K-C output already exists. "
            "Nothing was overwritten: "
            f"{OUTPUT_DIR}"
        )

    internal_rows = np.fromfile(
        INTERNAL_ROWS_PATH,
        dtype=np.int64
    )

    if not np.all(np.diff(internal_rows) > 0):
        raise RuntimeError("Internal row indices are not strictly increasing.")

    print("Internal training rows:", len(internal_rows))

    print("\nLoading group manifest...")

    manifest = pd.read_csv(
        MANIFEST_PATH,
        usecols=["matrix_row", "row_hash", "is_attack"],
        dtype={
            "matrix_row": np.int64,
            "row_hash": np.uint64,
            "is_attack": np.int8,
        },
    )

    if manifest["matrix_row"].duplicated().any():
        raise RuntimeError("Duplicate matrix_row values in manifest.")

    if manifest["is_attack"].isna().any():
        raise RuntimeError("Missing labels in group manifest.")

    if not set(manifest["is_attack"].unique()).issubset({0, 1}):
        raise RuntimeError("Unexpected target values in group manifest.")

    print("Manifest rows:", len(manifest))

    # Select only rows belonging to internal_train.
    internal_mask = np.zeros(len(manifest), dtype=bool)

    positions = np.searchsorted(
        internal_rows,
        manifest["matrix_row"].to_numpy()
    )

    valid_positions = positions < len(internal_rows)

    internal_mask[valid_positions] = (
        internal_rows[positions[valid_positions]]
        == manifest.loc[valid_positions, "matrix_row"].to_numpy()
    )

    internal_manifest = manifest.loc[internal_mask].copy()

    if len(internal_manifest) != len(internal_rows):
        raise RuntimeError(
            "Manifest/internal_train row alignment failed: "
            f"{len(internal_manifest)} vs {len(internal_rows)}"
        )

    print("Internal manifest rows:", len(internal_manifest))

    print("\nBuilding duplicate-group sizes...")

    group_sizes = (
        internal_manifest
        .groupby(["is_attack", "row_hash"], sort=False)
        .size()
        .rename("row_count")
        .reset_index()
    )

    rng = np.random.default_rng(SEED)
    selected_groups = set()
    selected_group_counts = {}
    selected_row_counts = {}

    targets = {
        0: TARGET_BENIGN_ROWS,
        1: TARGET_ATTACK_ROWS,
    }

    for label, target_rows in targets.items():
        class_groups = group_sizes[
            group_sizes["is_attack"] == label
        ].copy()

        if len(class_groups) < 3:
            raise RuntimeError(
                f"Not enough independent groups for class {label}."
            )

        order = rng.permutation(len(class_groups))
        shuffled = class_groups.iloc[order]

        accumulated_rows = 0
        accumulated_groups = 0

        for row in shuffled.itertuples(index=False):
            selected_groups.add(int(row.row_hash))
            accumulated_rows += int(row.row_count)
            accumulated_groups += 1

            if accumulated_rows >= target_rows:
                break

        selected_group_counts[label] = accumulated_groups
        selected_row_counts[label] = accumulated_rows

        print(
            f"Class {label}: target={target_rows:,}, "
            f"selected_rows={accumulated_rows:,}, "
            f"selected_groups={accumulated_groups:,}"
        )

    print("\nPreparing selected row mapping...")

    selected_manifest = internal_manifest[
        internal_manifest["row_hash"].isin(selected_groups)
    ].copy()

    if selected_manifest["matrix_row"].duplicated().any():
        raise RuntimeError("Selected manifest contains duplicate row indices.")

    selected_manifest = selected_manifest.sort_values("matrix_row")

    selected_row_ids = selected_manifest[
        "matrix_row"
    ].to_numpy(dtype=np.int64)

    selected_hash_by_row = dict(
        zip(
            selected_manifest["matrix_row"].astype(np.int64),
            selected_manifest["row_hash"].astype(np.uint64),
        )
    )

    selected_label_by_row = dict(
        zip(
            selected_manifest["matrix_row"].astype(np.int64),
            selected_manifest["is_attack"].astype(np.int8),
        )
    )

    print("Selected manifest rows:", len(selected_manifest))

    print("\nStreaming original raw training CSV...")

    offset = 0
    written_rows = 0
    first_chunk = True

    reader = pd.read_csv(
        SOURCE_CSV,
        chunksize=CHUNK_SIZE,
    )

    for chunk_number, chunk in enumerate(reader, start=1):
        chunk_rows = np.arange(
            offset,
            offset + len(chunk),
            dtype=np.int64
        )

        mask = np.isin(
            chunk_rows,
            selected_row_ids,
            assume_unique=True
        )

        if mask.any():
            selected = chunk.loc[mask].copy()
            selected_indices = chunk_rows[mask]

            selected.insert(0, "matrix_row", selected_indices)

            selected.insert(
                1,
                "row_hash",
                np.array(
                    [
                        selected_hash_by_row[int(i)]
                        for i in selected_indices
                    ],
                    dtype=np.uint64
                )
            )

            expected_labels = np.array(
                [
                    selected_label_by_row[int(i)]
                    for i in selected_indices
                ],
                dtype=np.int8
            )

            actual_labels = selected["is_attack"].to_numpy(dtype=np.int8)

            if not np.array_equal(expected_labels, actual_labels):
                raise RuntimeError(
                    "Raw CSV target does not match group manifest."
                )

            selected.to_csv(
                OUTPUT_CSV,
                mode="w" if first_chunk else "a",
                header=first_chunk,
                index=False,
            )

            first_chunk = False
            written_rows += len(selected)

        offset += len(chunk)

        if chunk_number % 5 == 0:
            print(
                f"Processed {offset:,} source rows; "
                f"sample rows written: {written_rows:,}"
            )

    if written_rows != len(selected_manifest):
        raise RuntimeError(
            "Output row count mismatch: "
            f"written={written_rows}, "
            f"expected={len(selected_manifest)}"
        )

    if first_chunk:
        raise RuntimeError("No sample rows were written.")

    print("\nReloading sample for verification...")

    sample = pd.read_csv(
        OUTPUT_CSV,
        dtype={"row_hash": "uint64"}
    )

    if len(sample) != written_rows:
        raise RuntimeError("Reloaded sample row count mismatch.")

    if sample["matrix_row"].duplicated().any():
        raise RuntimeError("Duplicate matrix_row values in sample.")

    if sample["row_hash"].nunique() != len(selected_groups):
        raise RuntimeError(
            "Selected group count does not match output group count."
        )

    group_label_counts = (
        sample.groupby("row_hash")["is_attack"].nunique()
    )

    if (group_label_counts > 1).any():
        raise RuntimeError("A duplicate group contains conflicting labels.")

    sample_counts = {
        str(int(label)): int(count)
        for label, count in sample["is_attack"].value_counts().items()
    }

    actual_group_counts = {
        str(int(label)): int(count)
        for label, count in (
            sample.groupby("is_attack")["row_hash"].nunique().items()
        )
    }

    metadata = {
        "experiment": "step_20k_group_aware_kernel_cv",
        "seed": SEED,
        "source_csv": str(SOURCE_CSV.relative_to(ROOT)),
        "source_manifest": str(MANIFEST_PATH.relative_to(ROOT)),
        "internal_train_index": str(INTERNAL_ROWS_PATH.relative_to(ROOT)),
        "sampling_method": (
            "Deterministic random selection of complete duplicate groups "
            "within internal_train, stratified by binary target."
        ),
        "target_rows": {
            "benign": TARGET_BENIGN_ROWS,
            "attack": TARGET_ATTACK_ROWS,
        },
        "actual_rows": {
            "benign": int((sample["is_attack"] == 0).sum()),
            "attack": int((sample["is_attack"] == 1).sum()),
        },
        "actual_groups": actual_group_counts,
        "total_rows": int(len(sample)),
        "total_groups": int(sample["row_hash"].nunique()),
        "class_counts": sample_counts,
        "class_prevalence": float(sample["is_attack"].mean()),
        "duplicate_groups_crossing_partitions": 0,
        "external_validation_used": False,
        "friday_test_used": False,
        "raw_features_preserved": True,
        "group_column": "row_hash",
        "row_identity_column": "matrix_row",
    }

    with METADATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n========== STEP 20K-C VERIFICATION ==========")
    print("Total rows:", len(sample))
    print("Unique groups:", sample["row_hash"].nunique())
    print("Class counts:")
    print(sample["is_attack"].value_counts().sort_index())
    print("Class prevalence:", round(sample["is_attack"].mean(), 6))
    print("Groups with conflicting labels:", int((group_label_counts > 1).sum()))
    print("Unique matrix rows:", sample["matrix_row"].nunique())
    print("Output CSV:", OUTPUT_CSV)
    print("Metadata:", METADATA_PATH)

    print("\nSTEP 20K-C COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
