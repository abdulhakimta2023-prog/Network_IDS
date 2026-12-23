"""
Intelligent Network Intrusion Detection System (CIC-IDS2017)
SVM Kernel Comparison, GridSearchCV Optimization & One-Class SVM Anomaly Detection.

Trains and evaluates:
  1. Stabilized Linear SVM (SGDClassifier hinge loss, full internal_train)
  2. Linear SVC (exact kernel, GridSearchCV)
  3. Polynomial SVC (exact kernel, GridSearchCV)
  4. RBF SVC (exact kernel, GridSearchCV)
  5. One-Class SVM (unsupervised anomaly detector trained strictly on BENIGN traffic)

Also benchmarks against the existing raw baseline:
  - artifacts/models/linear_svm_sgd_baseline.joblib

Saves:
  - artifacts/models/*.joblib
  - artifacts/preprocessors/svm_preprocessor.joblib
  - artifacts/metadata/model_results.json
  - artifacts/metadata/feature_importance.json
  - artifacts/metadata/dataset_summary.json
  - artifacts/metadata/sample_flows.json
  - reports/figures/*.png
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, OneClassSVM

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
INTERNAL_DIR = ROOT / "data/processed/cicids2017/internal_validation"
EXTERNAL_DIR = ROOT / "data/processed/cicids2017/external_internal_fit"
SPLITS_DIR = ROOT / "data/processed/cicids2017/splits"

MODEL_DIR = ROOT / "artifacts/models"
PREP_DIR = ROOT / "artifacts/preprocessors"
META_DIR = ROOT / "artifacts/metadata"
FIG_DIR = ROOT / "reports/figures"
RESULT_DIR = ROOT / "experiments/results"

for d in (MODEL_DIR, PREP_DIR, META_DIR, FIG_DIR, RESULT_DIR):
    d.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
N_FEATURES = 67
SELECTED_K = 30

# Row counts from preprocessing_metadata.json
INTERNAL_TRAIN_ROWS = 1_403_902
INTERNAL_VAL_ROWS = 247_747
EXTERNAL_VAL_ROWS = 438_802
TEST_ROWS = 703_245

# Kernel SVM stratified sample sizes (keeps GridSearchCV fast & accurate)
KERNEL_TRAIN_SAMPLES = 20_000
KERNEL_EVAL_SAMPLES = 40_000
OCSVM_TRAIN_BENIGN_SAMPLES = 15_000


def open_memmap(directory: Path, name: str, rows: int, cols: int | None = None) -> np.memmap:
    path = directory / name
    if cols is None:
        return np.memmap(path, dtype=np.uint8, mode="r", shape=(rows,))
    return np.memmap(path, dtype=np.float32, mode="r", shape=(rows, cols))


def stabilize(X: np.ndarray) -> np.ndarray:
    """Smooth, monotonic, leakage-free heavy-tail compression for network flow features."""
    X_arr = np.asarray(X, dtype=np.float32)
    X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=1e9, neginf=-1e9)
    return np.arcsinh(X_arr)


def stratified_indices(y: np.ndarray, n_total: int, seed: int = RANDOM_SEED) -> np.ndarray:
    """Return stratified sample indices preserving natural class ratio (with floor for minority class)."""
    rng = np.random.default_rng(seed)
    idx_pos = np.flatnonzero(y == 1)
    idx_neg = np.flatnonzero(y == 0)

    total = len(y)
    if n_total >= total:
        return np.arange(total)

    pos_frac = len(idx_pos) / total
    n_pos = max(min(len(idx_pos), int(round(n_total * pos_frac))), min(len(idx_pos), 500))
    n_neg = min(len(idx_neg), n_total - n_pos)

    sel_pos = rng.choice(idx_pos, size=n_pos, replace=False)
    sel_neg = rng.choice(idx_neg, size=n_neg, replace=False)
    indices = np.concatenate([sel_pos, sel_neg])
    rng.shuffle(indices)
    return np.sort(indices)


def balanced_train_indices(y: np.ndarray, n_total: int, seed: int = RANDOM_SEED) -> np.ndarray:
    """Return balanced 50/50 sample indices for training exact kernel SVMs."""
    rng = np.random.default_rng(seed)
    idx_pos = np.flatnonzero(y == 1)
    idx_neg = np.flatnonzero(y == 0)
    half = n_total // 2
    sel_pos = rng.choice(idx_pos, size=min(half, len(idx_pos)), replace=False)
    sel_neg = rng.choice(idx_neg, size=min(half, len(idx_neg)), replace=False)
    indices = np.concatenate([sel_pos, sel_neg])
    rng.shuffle(indices)
    return indices


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    has_both = len(np.unique(y_true)) == 2
    return {
        "samples": int(len(y_true)),
        "positives": int(np.sum(y_true == 1)),
        "negatives": int(np.sum(y_true == 0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if has_both else None,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)) if has_both else None,
        "average_precision": float(average_precision_score(y_true, scores)) if has_both else None,
        "fpr": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def extract_dataset_summary(meta: dict) -> dict:
    dist_path = ROOT / "data/manifests/cicids2017/source_file_label_distribution.csv"
    export_report = json.loads((SPLITS_DIR / "export_report.json").read_text(encoding="utf-8"))

    label_counts = {}
    day_counts = {}
    if dist_path.exists():
        df = pd.read_csv(dist_path)
        df["label"] = df["label"].astype(str).str.replace("\ufffd", "-", regex=False)
        for lbl, grp in df.groupby("label"):
            label_counts[lbl] = int(grp["records"].sum())
        for day, grp in df.groupby("collection_day"):
            benign = int(grp.loc[grp["label"] == "BENIGN", "records"].sum())
            attack = int(grp.loc[grp["label"] != "BENIGN", "records"].sum())
            day_counts[day] = {"benign": benign, "attack": attack, "total": benign + attack}

    total_records = sum(label_counts.values()) if label_counts else export_report["total_processed"]
    benign_total = label_counts.get("BENIGN", 0)
    attack_total = total_records - benign_total

    return {
        "dataset": "CIC-IDS2017",
        "source": "Canadian Institute for Cybersecurity",
        "total_records": int(total_records),
        "benign_records": int(benign_total),
        "attack_records": int(attack_total),
        "attack_ratio": round(attack_total / total_records, 4) if total_records else 0,
        "raw_features": 78,
        "model_features": int(meta["feature_count"]),
        "selected_features": SELECTED_K,
        "removed_constant_features": meta.get("removed_training_constant_features", []),
        "label_distribution": dict(sorted(label_counts.items(), key=lambda kv: kv[1], reverse=True)),
        "collection_days": day_counts,
        "splits": {
            "internal_train": {"rows": INTERNAL_TRAIN_ROWS, "attack_types": list(export_report["partitions"]["train"]["labels"].keys())},
            "internal_validation": {"rows": INTERNAL_VAL_ROWS, "attack_types": list(export_report["partitions"]["train"]["labels"].keys())},
            "external_validation": {"rows": EXTERNAL_VAL_ROWS, "attack_types": list(export_report["partitions"]["validation"]["labels"].keys())},
            "test": {"rows": TEST_ROWS, "attack_types": list(export_report["partitions"]["test"]["labels"].keys())},
        },
    }


def extract_sample_flows(feature_names: list[str], n_per_label: int = 8) -> list[dict]:
    """Extract realistic labeled network flow samples from test.csv & validation.csv for live dashboard testing."""
    samples = []
    sources = [
        ("test", SPLITS_DIR / "test.csv", ["BENIGN", "DDoS", "PortScan", "Bot"]),
        ("validation", SPLITS_DIR / "validation.csv", ["Web Attack", "Infiltration"]),
    ]

    for split_name, path, target_prefixes in sources:
        if not path.exists():
            continue
        collected = {p: 0 for p in target_prefixes}
        for chunk in pd.read_csv(path, chunksize=50_000, low_memory=False):
            chunk.columns = [c.strip() for c in chunk.columns]
            label_col = "Label" if "Label" in chunk.columns else "label"
            labels = chunk[label_col].astype(str).str.strip()

            for prefix in target_prefixes:
                if collected[prefix] >= n_per_label:
                    continue
                mask = labels.str.startswith(prefix) if prefix != "BENIGN" else (labels == "BENIGN")
                sub = chunk.loc[mask]
                if sub.empty:
                    continue
                need = n_per_label - collected[prefix]
                take = sub.sample(n=min(need, len(sub)), random_state=RANDOM_SEED)
                for _, row in take.iterrows():
                    feat_dict = {}
                    for fname in feature_names:
                        val = row.get(fname, 0.0)
                        try:
                            fval = float(val)
                            if not np.isfinite(fval):
                                fval = 0.0
                        except (TypeError, ValueError):
                            fval = 0.0
                        feat_dict[fname] = round(fval, 4)
                    raw_label = str(row[label_col]).replace("\ufffd", "-").strip()
                    samples.append({
                        "id": f"{split_name}_{len(samples)+1:03d}",
                        "split": split_name,
                        "true_label": raw_label,
                        "is_attack": 0 if raw_label == "BENIGN" else 1,
                        "features": feat_dict,
                    })
                    collected[prefix] += 1
            if all(v >= n_per_label for v in collected.values()):
                break
    return samples


def generate_figures(results: dict, feature_ranking: list[dict], summary: dict) -> None:
    sns.set_theme(style="darkgrid")

    # 1. Kernel comparison on internal_validation
    model_names = []
    precisions, recalls, f1s, rocs = [], [], [], []
    for key, info in results["models"].items():
        m = info["metrics"].get("internal_validation")
        if not m:
            continue
        model_names.append(info["display_name"])
        precisions.append(m["precision"])
        recalls.append(m["recall"])
        f1s.append(m["f1_score"])
        rocs.append(m["roc_auc"] or 0.0)

    x = np.arange(len(model_names))
    w = 0.2
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - 1.5 * w, precisions, w, label="Precision", color="#38bdf8")
    ax.bar(x - 0.5 * w, recalls, w, label="Recall", color="#a78bfa")
    ax.bar(x + 0.5 * w, f1s, w, label="F1-Score", color="#34d399")
    ax.bar(x + 1.5 * w, rocs, w, label="ROC-AUC", color="#fbbf24")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("SVM Model & Kernel Comparison (Internal Validation Split)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "svm_kernel_comparison.png", dpi=150)
    plt.close()

    # 2. Confusion matrix for best supervised model across splits
    best_key = results["best_supervised_model"]
    best_info = results["models"][best_key]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, split_name in zip(axes, ["internal_validation", "external_validation", "test"]):
        cm = best_info["metrics"][split_name]["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        sns.heatmap(
            mat, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["Pred BENIGN", "Pred ATTACK"],
            yticklabels=["True BENIGN", "True ATTACK"],
        )
        title = split_name.replace("_", " ").title()
        f1 = best_info["metrics"][split_name]["f1_score"]
        ax.set_title(f"{title}\nF1={f1:.3f}")
    fig.suptitle(f"Confusion Matrices — {best_info['display_name']}", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "best_svm_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Top 15 selected features (ANOVA F-score)
    top_f = feature_ranking[:15][::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh([f["name"] for f in top_f], [f["f_score"] for f in top_f], color="#38bdf8")
    ax.set_xlabel("ANOVA F-Score (internal_train)")
    ax.set_title("Top 15 Selected Network Traffic Features")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "top_selected_features.png", dpi=150)
    plt.close()

    # 4. Attack distribution (log scale)
    dist = summary["label_distribution"]
    items = [(k, v) for k, v in dist.items() if k != "BENIGN"][::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh([k for k, _ in items], [v for _, v in items], color="#f87171")
    ax.set_xscale("log")
    ax.set_xlabel("Flow Count (log scale)")
    ax.set_title("CIC-IDS2017 Attack Type Distribution")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "attack_distribution.png", dpi=150)
    plt.close()


def main() -> None:
    t0 = time.time()
    print("=" * 68)
    print("INTELLIGENT NETWORK IDS — SVM KERNEL SUITE & ANOMALY DETECTION")
    print("=" * 68)

    meta = json.loads((INTERNAL_DIR / "preprocessing_metadata.json").read_text(encoding="utf-8"))
    feature_names = meta["feature_names"]
    train_stats = meta["training_statistics"]

    # Load memmaps
    X_int_train = open_memmap(INTERNAL_DIR, "internal_train_X.dat", INTERNAL_TRAIN_ROWS, N_FEATURES)
    y_int_train = open_memmap(INTERNAL_DIR, "internal_train_y.dat", INTERNAL_TRAIN_ROWS)

    X_int_val = open_memmap(INTERNAL_DIR, "internal_validation_X.dat", INTERNAL_VAL_ROWS, N_FEATURES)
    y_int_val = open_memmap(INTERNAL_DIR, "internal_validation_y.dat", INTERNAL_VAL_ROWS)

    X_ext_val = open_memmap(EXTERNAL_DIR, "validation_X.dat", EXTERNAL_VAL_ROWS, N_FEATURES)
    y_ext_val = open_memmap(EXTERNAL_DIR, "validation_y.dat", EXTERNAL_VAL_ROWS)

    X_test = open_memmap(EXTERNAL_DIR, "test_X.dat", TEST_ROWS, N_FEATURES)
    y_test = open_memmap(EXTERNAL_DIR, "test_y.dat", TEST_ROWS)

    # ── 1. Stratified eval slices (natural class distribution) ─────────────
    print("\n[1/6] Preparing stratified training & evaluation subsets...")
    idx_bal_train = balanced_train_indices(y_int_train, KERNEL_TRAIN_SAMPLES)
    X_ktrain_raw = np.asarray(X_int_train[idx_bal_train], dtype=np.float32)
    y_ktrain = np.asarray(y_int_train[idx_bal_train], dtype=np.uint8)

    idx_int_val = stratified_indices(y_int_val, KERNEL_EVAL_SAMPLES)
    idx_ext_val = stratified_indices(y_ext_val, KERNEL_EVAL_SAMPLES)
    idx_test = stratified_indices(y_test, KERNEL_EVAL_SAMPLES)

    X_iv_raw = np.asarray(X_int_val[idx_int_val], dtype=np.float32)
    y_iv = np.asarray(y_int_val[idx_int_val], dtype=np.uint8)

    X_ev_raw = np.asarray(X_ext_val[idx_ext_val], dtype=np.float32)
    y_ev = np.asarray(y_ext_val[idx_ext_val], dtype=np.uint8)

    X_te_raw = np.asarray(X_test[idx_test], dtype=np.float32)
    y_te = np.asarray(y_test[idx_test], dtype=np.uint8)

    print(f"  Balanced kernel train : {len(y_ktrain):,} (pos={int(y_ktrain.sum()):,})")
    print(f"  Internal val slice    : {len(y_iv):,} (pos={int(y_iv.sum()):,})")
    print(f"  External val slice    : {len(y_ev):,} (pos={int(y_ev.sum()):,})")
    print(f"  Test slice            : {len(y_te):,} (pos={int(y_te.sum()):,})")

    # ── 2. Leakage-free stabilization + StandardScaler + SelectKBest ───────
    print("\n[2/6] Fitting stabilization, StandardScaler, and SelectKBest(k=30)...")
    scaler = StandardScaler()
    X_ktrain_scaled = scaler.fit_transform(stabilize(X_ktrain_raw))

    selector = SelectKBest(score_func=f_classif, k=SELECTED_K)
    X_ktrain_sel = selector.fit_transform(X_ktrain_scaled, y_ktrain)

    X_iv_sel = selector.transform(scaler.transform(stabilize(X_iv_raw)))
    X_ev_sel = selector.transform(scaler.transform(stabilize(X_ev_raw)))
    X_te_sel = selector.transform(scaler.transform(stabilize(X_te_raw)))

    # Save feature ranking
    scores_arr = np.nan_to_num(selector.scores_, nan=0.0, posinf=0.0)
    selected_mask = selector.get_support()
    feature_ranking = sorted(
        [
            {
                "name": feature_names[i],
                "index": i,
                "f_score": round(float(scores_arr[i]), 2),
                "selected": bool(selected_mask[i]),
            }
            for i in range(N_FEATURES)
        ],
        key=lambda d: d["f_score"],
        reverse=True,
    )
    selected_features = [feature_names[i] for i in range(N_FEATURES) if selected_mask[i]]

    # Save preprocessor bundle (includes training RobustScaler medians/IQRs for raw API inference)
    preprocessor_bundle = {
        "feature_names": feature_names,
        "selected_features": selected_features,
        "selected_indices": [int(i) for i in np.flatnonzero(selected_mask)],
        "robust_medians": np.array([train_stats[f]["median"] for f in feature_names], dtype=np.float32),
        "robust_scales": np.array(
            [train_stats[f]["scale"] if train_stats[f]["scale"] != 0 else 1.0 for f in feature_names],
            dtype=np.float32,
        ),
        "scaler": scaler,
        "selector": selector,
    }
    joblib.dump(preprocessor_bundle, PREP_DIR / "svm_preprocessor.joblib")
    print(f"  Saved preprocessor bundle ({SELECTED_K}/{N_FEATURES} features selected).")

    # ── 3. Stabilized Linear SVM (SGD hinge loss on full internal_train) ───
    print("\n[3/6] Training stabilized Linear SVM (SGD) on full internal_train...")
    t_sgd = time.time()
    rng = np.random.default_rng(RANDOM_SEED)
    counts = np.bincount(y_int_train, minlength=2)
    cw = {0: INTERNAL_TRAIN_ROWS / (2.0 * int(counts[0])), 1: INTERNAL_TRAIN_ROWS / (2.0 * int(counts[1]))}

    sgd_svm = SGDClassifier(
        loss="hinge",
        penalty="l2",
        alpha=1e-4,
        fit_intercept=True,
        max_iter=1,
        tol=None,
        shuffle=False,
        random_state=RANDOM_SEED,
        learning_rate="optimal",
        average=True,
    )
    batch_size = 16_384
    for epoch in range(1, 4):
        perm = rng.permutation(INTERNAL_TRAIN_ROWS)
        for bi, start in enumerate(range(0, INTERNAL_TRAIN_ROWS, batch_size)):
            bidx = perm[start : start + batch_size]
            Xb = selector.transform(scaler.transform(stabilize(X_int_train[bidx])))
            yb = np.asarray(y_int_train[bidx], dtype=np.uint8)
            sw = np.where(yb == 1, cw[1], cw[0]).astype(np.float64)
            if epoch == 1 and bi == 0:
                sgd_svm.partial_fit(Xb, yb, classes=np.array([0, 1], dtype=np.uint8), sample_weight=sw)
            else:
                sgd_svm.partial_fit(Xb, yb, sample_weight=sw)
    sgd_train_sec = round(time.time() - t_sgd, 2)
    joblib.dump(sgd_svm, MODEL_DIR / "linear_svm_stabilized.joblib")
    print(f"  Trained in {sgd_train_sec}s.")

    # ── 4. Exact SVM Kernel Comparison with GridSearchCV ───────────────────
    print("\n[4/6] Running GridSearchCV for Linear, Polynomial, and RBF SVM kernels...")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)

    kernel_configs = {
        "linear_svc": {
            "display_name": "Linear SVM (SVC)",
            "kernel": "linear",
            "param_grid": {
                "C": [0.1, 1.0, 5.0],
            },
        },
        "poly_svc": {
            "display_name": "Polynomial SVM (SVC)",
            "kernel": "poly",
            "param_grid": {
                "C": [0.5, 2.0, 10.0],
                "degree": [2, 3],
                "gamma": ["scale"],
                "coef0": [0.0, 1.0],
            },
        },
        "rbf_svc": {
            "display_name": "RBF SVM (SVC)",
            "kernel": "rbf",
            "param_grid": {
                "C": [1.0, 5.0, 20.0],
                "gamma": ["scale", 0.05, 0.2],
            },
        },
    }

    trained_models = {}
    grid_summaries = {}

    for key, cfg in kernel_configs.items():
        print(f"  -> GridSearchCV: {cfg['display_name']} ...")
        tk = time.time()
        gs = GridSearchCV(
            estimator=SVC(kernel=cfg["kernel"], cache_size=500, random_state=RANDOM_SEED),
            param_grid=cfg["param_grid"],
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            refit=True,
            verbose=0,
        )
        gs.fit(X_ktrain_sel, y_ktrain)
        elapsed = round(time.time() - tk, 2)
        best_est = gs.best_estimator_
        joblib.dump(best_est, MODEL_DIR / f"{key}.joblib")
        trained_models[key] = (cfg["display_name"], best_est, elapsed)

        cv_rows = []
        for i in range(len(gs.cv_results_["params"])):
            cv_rows.append({
                "params": {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in gs.cv_results_["params"][i].items()},
                "mean_f1": round(float(gs.cv_results_["mean_test_score"][i]), 4),
                "std_f1": round(float(gs.cv_results_["std_test_score"][i]), 4),
                "rank": int(gs.cv_results_["rank_test_score"][i]),
            })
        cv_rows.sort(key=lambda r: r["rank"])

        grid_summaries[key] = {
            "best_params": {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in gs.best_params_.items()},
            "best_cv_f1": round(float(gs.best_score_), 4),
            "search_seconds": elapsed,
            "results": cv_rows,
        }
        print(f"     Best params={gs.best_params_}, CV F1={gs.best_score_:.4f} ({elapsed}s)")

    # ── 5. One-Class SVM for Unsupervised Anomaly Detection ────────────────
    print("\n[5/6] Training One-Class SVM anomaly detector (BENIGN only)...")
    toc = time.time()
    rng_oc = np.random.default_rng(RANDOM_SEED)
    benign_idx_all = np.flatnonzero(y_int_train == 0)
    oc_idx = rng_oc.choice(benign_idx_all, size=OCSVM_TRAIN_BENIGN_SAMPLES, replace=False)
    X_oc_train = selector.transform(scaler.transform(stabilize(X_int_train[oc_idx])))

    ocsvm = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale", cache_size=500)
    ocsvm.fit(X_oc_train)
    oc_train_sec = round(time.time() - toc, 2)
    joblib.dump(ocsvm, MODEL_DIR / "one_class_svm.joblib")
    print(f"  One-Class SVM trained on {len(oc_idx):,} BENIGN flows in {oc_train_sec}s.")

    # ── 6. Evaluate All Models Across All Splits ───────────────────────────
    print("\n[6/6] Evaluating all models on internal_val, external_val, and test...")
    eval_splits = {
        "internal_validation": (X_iv_raw, X_iv_sel, y_iv),
        "external_validation": (X_ev_raw, X_ev_sel, y_ev),
        "test": (X_te_raw, X_te_sel, y_te),
    }

    results_models = {}

    # 6a. Raw baseline (if present)
    raw_base_path = MODEL_DIR / "linear_svm_sgd_baseline.joblib"
    if raw_base_path.exists():
        raw_base = joblib.load(raw_base_path)
        m_dict = {}
        for sname, (Xraw, _, ytrue) in eval_splits.items():
            scores = raw_base.decision_function(Xraw)
            preds = (scores >= 0.0).astype(np.uint8)
            m_dict[sname] = compute_metrics(ytrue, preds, scores)
        results_models["raw_baseline_sgd"] = {
            "display_name": "Raw Linear SVM (Baseline)",
            "type": "supervised",
            "kernel": "linear",
            "training_seconds": 2.73,
            "best_params": {"loss": "hinge", "alpha": 1e-4, "stabilization": "none"},
            "metrics": m_dict,
        }

    # 6b. Stabilized SGD Linear SVM
    m_dict = {}
    for sname, (_, Xsel, ytrue) in eval_splits.items():
        scores = sgd_svm.decision_function(Xsel)
        preds = (scores >= 0.0).astype(np.uint8)
        m_dict[sname] = compute_metrics(ytrue, preds, scores)
    results_models["linear_svm_stabilized"] = {
        "display_name": "Stabilized Linear SVM (SGD)",
        "type": "supervised",
        "kernel": "linear",
        "training_seconds": sgd_train_sec,
        "best_params": {"loss": "hinge", "alpha": 1e-4, "stabilization": "arcsinh+StandardScaler"},
        "metrics": m_dict,
    }

    # 6c. Exact SVC kernels
    for key, (disp, est, elapsed) in trained_models.items():
        m_dict = {}
        for sname, (_, Xsel, ytrue) in eval_splits.items():
            scores = est.decision_function(Xsel)
            preds = est.predict(Xsel)
            m_dict[sname] = compute_metrics(ytrue, preds, scores)
        results_models[key] = {
            "display_name": disp,
            "type": "supervised",
            "kernel": kernel_configs[key]["kernel"],
            "training_seconds": elapsed,
            "best_params": grid_summaries[key]["best_params"],
            "grid_search": grid_summaries[key],
            "metrics": m_dict,
        }

    # 6d. One-Class SVM (anomaly score = -decision_function; higher = more anomalous)
    m_dict = {}
    for sname, (_, Xsel, ytrue) in eval_splits.items():
        raw_dec = ocsvm.decision_function(Xsel)
        anomaly_scores = -raw_dec
        preds = (raw_dec < 0).astype(np.uint8)  # -1 in sklearn = anomaly = 1
        m_dict[sname] = compute_metrics(ytrue, preds, anomaly_scores)
    results_models["one_class_svm"] = {
        "display_name": "One-Class SVM (Anomaly)",
        "type": "unsupervised",
        "kernel": "rbf",
        "training_seconds": oc_train_sec,
        "best_params": {"nu": 0.05, "gamma": "scale", "kernel": "rbf"},
        "metrics": m_dict,
    }

    # Determine best supervised model by internal_validation F1
    supervised_keys = ["linear_svm_stabilized", "linear_svc", "poly_svc", "rbf_svc"]
    best_sup = max(
        supervised_keys,
        key=lambda k: results_models[k]["metrics"]["internal_validation"]["f1_score"],
    )

    results = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "dataset": "CIC-IDS2017",
        "feature_count_original": N_FEATURES,
        "feature_count_selected": SELECTED_K,
        "kernel_train_samples": KERNEL_TRAIN_SAMPLES,
        "eval_slice_samples": KERNEL_EVAL_SAMPLES,
        "ocsvm_train_benign_samples": OCSVM_TRAIN_BENIGN_SAMPLES,
        "best_supervised_model": best_sup,
        "models": results_models,
    }

    # Persist metadata JSONs
    summary = extract_dataset_summary(meta)
    sample_flows = extract_sample_flows(feature_names, n_per_label=8)

    (META_DIR / "model_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (META_DIR / "feature_importance.json").write_text(json.dumps(feature_ranking, indent=2), encoding="utf-8")
    (META_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (META_DIR / "sample_flows.json").write_text(json.dumps(sample_flows, indent=2), encoding="utf-8")

    # Also write CSV summary for reports/
    csv_rows = []
    for key, info in results_models.items():
        for sname, m in info["metrics"].items():
            csv_rows.append({
                "model_key": key,
                "model_name": info["display_name"],
                "kernel": info["kernel"],
                "split": sname,
                "precision": round(m["precision"], 4),
                "recall": round(m["recall"], 4),
                "f1_score": round(m["f1_score"], 4),
                "accuracy": round(m["accuracy"], 4),
                "roc_auc": round(m["roc_auc"], 4) if m["roc_auc"] is not None else None,
                "average_precision": round(m["average_precision"], 4) if m["average_precision"] is not None else None,
                "fpr": round(m["fpr"], 4),
                "tn": m["confusion_matrix"]["tn"],
                "fp": m["confusion_matrix"]["fp"],
                "fn": m["confusion_matrix"]["fn"],
                "tp": m["confusion_matrix"]["tp"],
            })
    pd.DataFrame(csv_rows).to_csv(RESULT_DIR / "svm_comparison_summary.csv", index=False)

    # Generate figures
    generate_figures(results, feature_ranking, summary)

    # Print leaderboard
    print("\n" + "=" * 88)
    print(f"{'MODEL':<30} {'SPLIT':<14} {'PREC':>7} {'REC':>7} {'F1':>7} {'AUC':>7} {'FPR':>7}")
    print("-" * 88)
    for key, info in results_models.items():
        for sname in ("internal_validation", "test"):
            m = info["metrics"][sname]
            auc = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "  N/A "
            print(
                f"{info['display_name']:<30} {sname:<14} "
                f"{m['precision']:>7.4f} {m['recall']:>7.4f} {m['f1_score']:>7.4f} "
                f"{auc:>7} {m['fpr']:>7.4f}"
            )
    print("=" * 88)
    print(f"Best supervised model : {results_models[best_sup]['display_name']} ({best_sup})")
    print(f"Sample flows saved    : {len(sample_flows)}")
    print(f"Total pipeline time   : {round(time.time() - t0, 1)}s")


if __name__ == "__main__":
    main()
