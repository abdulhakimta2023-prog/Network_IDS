import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_curve

ROOT = Path(__file__).resolve().parents[2]

MATRIX_DIR = ROOT / "data/processed/cicids2017/internal_validation"
RESULT_DIR = ROOT / "experiments/results"

SCORES_PATH = (
    RESULT_DIR / "linear_svm_sgd_baseline_validation_scores.npy"
)

OUTPUT_PATH = (
    RESULT_DIR / "linear_svm_sgd_baseline_threshold_analysis.csv"
)

ROWS = 247_747
RECALL_TARGETS = [0.90, 0.95, 0.99]
PRECISION_TARGETS = [0.50, 0.70, 0.80]


def calculate_metrics(y, scores, threshold):
    predictions = scores >= threshold

    tp = int(np.sum((y == 1) & predictions))
    fp = int(np.sum((y == 0) & predictions))
    fn = int(np.sum((y == 1) & ~predictions))
    tn = int(np.sum((y == 0) & ~predictions))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
        "total_alerts": tp + fp,
        "false_positive_rate": fp / (fp + tn),
    }


def main():
    print("========== STEP 20D: THRESHOLD ANALYSIS ==========")

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {OUTPUT_PATH}"
        )

    if not SCORES_PATH.exists():
        raise FileNotFoundError(SCORES_PATH)

    y_path = MATRIX_DIR / "internal_validation_y.dat"

    if not y_path.exists():
        raise FileNotFoundError(y_path)

    scores = np.load(SCORES_PATH, allow_pickle=False)

    if scores.shape != (ROWS,) or not np.isfinite(scores).all():
        raise RuntimeError("Invalid saved decision scores.")

    y = np.memmap(
        y_path,
        dtype=np.uint8,
        mode="r",
        shape=(ROWS,),
    )

    if np.bincount(y, minlength=2).tolist() != [207_771, 39_976]:
        raise RuntimeError("Unexpected validation target counts.")

    precision, recall, thresholds = precision_recall_curve(
        y, scores
    )

    candidates = []

    # Original default threshold.
    candidates.append({
        "candidate": "default_threshold",
        "target": "",
        "threshold": 0.0,
    })

    # Highest available threshold that still meets each recall target.
    for target in RECALL_TARGETS:
        eligible = np.flatnonzero(recall[:-1] >= target)

        if len(eligible):
            i = int(eligible[-1])
            candidates.append({
                "candidate": "recall_target",
                "target": target,
                "threshold": float(thresholds[i]),
            })
        else:
            print(f"Recall target {target:.0%}: unavailable")

    # Lowest available threshold that meets each precision target.
    for target in PRECISION_TARGETS:
        eligible = np.flatnonzero(precision[:-1] >= target)

        if len(eligible):
            i = int(eligible[0])
            candidates.append({
                "candidate": "precision_target",
                "target": target,
                "threshold": float(thresholds[i]),
            })
        else:
            print(f"Precision target {target:.0%}: unavailable")

    rows = []

    for candidate in candidates:
        result = calculate_metrics(
            y,
            scores,
            candidate["threshold"],
        )

        rows.append({
            **candidate,
            **result,
        })

    columns = [
        "candidate",
        "target",
        "threshold",
        "precision",
        "recall",
        "f1_score",
        "true_negative",
        "false_positive",
        "false_negative",
        "true_positive",
        "total_alerts",
        "false_positive_rate",
    ]

    with OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print("\nTHRESHOLD COMPARISON")
    print(
        f"{'Candidate':<20}"
        f"{'Target':>9}"
        f"{'Precision':>12}"
        f"{'Recall':>10}"
        f"{'F1':>9}"
        f"{'FP':>11}"
        f"{'FN':>10}"
        f"{'Alerts':>11}"
    )

    for row in rows:
        target = (
            f"{row['target']:.0%}"
            if row["target"] != ""
            else "-"
        )

        print(
            f"{row['candidate']:<20}"
            f"{target:>9}"
            f"{row['precision']:>12.4f}"
            f"{row['recall']:>10.4f}"
            f"{row['f1_score']:>9.4f}"
            f"{row['false_positive']:>11,}"
            f"{row['false_negative']:>10,}"
            f"{row['total_alerts']:>11,}"
        )

    print("\nOUTPUT:", OUTPUT_PATH)
    print("TEST DATA USED: NO")
    print("STEP 20D: ANALYSIS COMPLETED")


if __name__ == "__main__":
    main()
