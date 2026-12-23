import csv
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score


ROOT = Path(__file__).resolve().parents[2]

MATRIX_DIR = (
    ROOT / "data/processed/cicids2017/internal_validation"
)

MODEL_DIR = ROOT / "artifacts/models"
RESULT_DIR = ROOT / "experiments/results"
LOG_DIR = ROOT / "experiments/logs"

MODEL_PATH = MODEL_DIR / "linear_svm_sgd_baseline.joblib"
METRICS_PATH = RESULT_DIR / "linear_svm_sgd_baseline_metrics.csv"
METADATA_PATH = RESULT_DIR / "linear_svm_sgd_baseline_metadata.json"
LOG_PATH = LOG_DIR / "linear_svm_sgd_baseline.log"

N_FEATURES = 67
TRAIN_ROWS = 1_403_902
VALIDATION_ROWS = 247_747

BATCH_SIZE = 8_192
EPOCHS = 5
RANDOM_SEED = 42

EXPECTED_TRAIN_COUNTS = {
    0: 1_177_371,
    1: 226_531,
}

EXPECTED_VALIDATION_COUNTS = {
    0: 207_771,
    1: 39_976,
}


def log(message):
    print(message, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(message + "\n")


def open_matrix(name, rows, columns=None):
    path = MATRIX_DIR / name

    if not path.exists():
        raise FileNotFoundError(path)

    if columns is None:
        expected_size = rows
        shape = (rows,)
        dtype = np.uint8
    else:
        expected_size = rows * columns * 4
        shape = (rows, columns)
        dtype = np.float32

    if path.stat().st_size != expected_size:
        raise RuntimeError(
            f"Unexpected file size for {name}: "
            f"{path.stat().st_size}"
        )

    return np.memmap(
        path,
        dtype=dtype,
        mode="r",
        shape=shape,
    )


def evaluate_validation(model, X, y):
    scores = np.empty(VALIDATION_ROWS, dtype=np.float64)

    for start in range(0, VALIDATION_ROWS, 20_000):
        end = min(start + 20_000, VALIDATION_ROWS)
        scores[start:end] = model.decision_function(X[start:end])

    ap = average_precision_score(y, scores)

    del scores
    return float(ap)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    outputs = [
        MODEL_PATH,
        METRICS_PATH,
        METADATA_PATH,
        LOG_PATH,
    ]

    existing = [str(p) for p in outputs if p.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing experiment outputs:\n"
            + "\n".join(existing)
        )

    log("========== LINEAR SVM BASELINE ==========")
    log(f"Training rows: {TRAIN_ROWS}")
    log(f"Validation rows: {VALIDATION_ROWS}")
    log(f"Features: {N_FEATURES}")
    log(f"Batch size: {BATCH_SIZE}")
    log(f"Epochs: {EPOCHS}")
    log(f"Random seed: {RANDOM_SEED}")

    X_train = open_matrix(
        "internal_train_X.dat",
        TRAIN_ROWS,
        N_FEATURES,
    )
    y_train = open_matrix(
        "internal_train_y.dat",
        TRAIN_ROWS,
    )

    X_validation = open_matrix(
        "internal_validation_X.dat",
        VALIDATION_ROWS,
        N_FEATURES,
    )
    y_validation = open_matrix(
        "internal_validation_y.dat",
        VALIDATION_ROWS,
    )

    train_counts = np.bincount(y_train, minlength=2)
    validation_counts = np.bincount(
        y_validation,
        minlength=2,
    )

    if {
        0: int(train_counts[0]),
        1: int(train_counts[1]),
    } != EXPECTED_TRAIN_COUNTS:
        raise RuntimeError("Training class counts do not match.")

    if {
        0: int(validation_counts[0]),
        1: int(validation_counts[1]),
    } != EXPECTED_VALIDATION_COUNTS:
        raise RuntimeError("Validation class counts do not match.")

    if not np.isfinite(X_train[:10_000]).all():
        raise RuntimeError("Training matrix contains invalid values.")

    if not np.isfinite(X_validation[:10_000]).all():
        raise RuntimeError("Validation matrix contains invalid values.")

    # Explicit balanced class weights.
    total = TRAIN_ROWS
    class_weights = {
        0: total / (2.0 * int(train_counts[0])),
        1: total / (2.0 * int(train_counts[1])),
    }

    log(f"Training class weights: {class_weights}")

    model = SGDClassifier(
        loss="hinge",
        penalty="l2",
        alpha=0.0001,
        fit_intercept=True,
        max_iter=1,
        tol=None,
        shuffle=False,
        random_state=RANDOM_SEED,
        learning_rate="optimal",
        average=True,
    )

    rng = np.random.default_rng(RANDOM_SEED)

    best_ap = -1.0
    best_epoch = None
    history = []

    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        # Deterministic row-level shuffle.
        indices = rng.permutation(TRAIN_ROWS)

        batches = 0

        for batch_number, start in enumerate(
            range(0, TRAIN_ROWS, BATCH_SIZE),
            start=1,
        ):
            end = min(start + BATCH_SIZE, TRAIN_ROWS)
            batch_indices = indices[start:end]

            X_batch = np.asarray(
                X_train[batch_indices],
                dtype=np.float32,
                order="C",
            )
            y_batch = np.asarray(
                y_train[batch_indices],
                dtype=np.uint8,
            )

            sample_weights = np.where(
                y_batch == 1,
                class_weights[1],
                class_weights[0],
            ).astype(np.float64)

            if epoch == 1 and batch_number == 1:
                model.partial_fit(
                    X_batch,
                    y_batch,
                    classes=np.array([0, 1], dtype=np.uint8),
                    sample_weight=sample_weights,
                )
            else:
                model.partial_fit(
                    X_batch,
                    y_batch,
                    sample_weight=sample_weights,
                )

            batches += 1

            if batch_number % 40 == 0:
                log(
                    f"Epoch {epoch}/{EPOCHS}: "
                    f"{end:,}/{TRAIN_ROWS:,} rows processed"
                )

            del X_batch, y_batch, sample_weights, batch_indices

        del indices

        validation_ap = evaluate_validation(
            model,
            X_validation,
            y_validation,
        )

        elapsed = time.time() - epoch_start

        record = {
            "epoch": epoch,
            "validation_average_precision": validation_ap,
            "batches": batches,
            "epoch_seconds": round(elapsed, 2),
        }
        history.append(record)

        log(
            f"Epoch {epoch}: "
            f"validation AP={validation_ap:.6f}, "
            f"time={elapsed:.1f}s"
        )

        if validation_ap > best_ap:
            best_ap = validation_ap
            best_epoch = epoch

            joblib.dump(model, MODEL_PATH)

            log(
                f"New best checkpoint saved: "
                f"epoch={best_epoch}, AP={best_ap:.6f}"
            )

    with METRICS_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "validation_average_precision",
                "batches",
                "epoch_seconds",
            ],
        )
        writer.writeheader()
        writer.writerows(history)

    metadata = {
        "experiment": "linear_svm_sgd_baseline",
        "algorithm": "SGDClassifier",
        "loss": "hinge",
        "description": (
            "Incremental linear SVM objective trained with SGD."
        ),
        "training_partition": "internal_train",
        "validation_partition": "internal_validation",
        "test_used": False,
        "feature_count": N_FEATURES,
        "training_rows": TRAIN_ROWS,
        "validation_rows": VALIDATION_ROWS,
        "batch_size": BATCH_SIZE,
        "epochs_requested": EPOCHS,
        "best_epoch": best_epoch,
        "best_validation_average_precision": best_ap,
        "class_weights": class_weights,
        "random_seed": RANDOM_SEED,
        "learning_rate": "optimal",
        "alpha": 0.0001,
        "average": True,
        "epoch_history": history,
        "total_training_seconds": round(
            time.time() - start_time,
            2,
        ),
    }

    with METADATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    log("========== TRAINING COMPLETED ==========")
    log(f"Best epoch: {best_epoch}")
    log(f"Best validation AP: {best_ap:.6f}")
    log(f"Model: {MODEL_PATH}")
    log(f"Metrics: {METRICS_PATH}")
    log(f"Metadata: {METADATA_PATH}")


if __name__ == "__main__":
    main()
