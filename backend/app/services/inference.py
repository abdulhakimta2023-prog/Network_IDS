"""Inference and artifact-loading service for the Intelligent Network IDS."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = ROOT / "artifacts/models"
PREP_DIR = ROOT / "artifacts/preprocessors"
META_DIR = ROOT / "artifacts/metadata"
DB_PATH = ROOT / "backend/alerts.db"

FROZEN_DECISION_PATH = (
    ROOT / "experiments/step20k_threshold_analysis/frozen_model_selection_decision.json"
)
FROZEN_OC_META_PATH = (
    ROOT / "experiments/step20k_one_class_svm/one_class_svm_metadata.json"
)
FROZEN_FRI_METRICS_PATH = (
    ROOT / "experiments/step20k_friday_final/friday_final_metrics.csv"
)
FROZEN_FRI_FAMILY_PATH = (
    ROOT / "experiments/step20k_friday_final/friday_final_per_family.csv"
)
FROZEN_THU_DELTA_PATH = (
    ROOT / "reports/step20k_final_tables/thursday_vs_friday_delta.csv"
)

MODEL_FILE_MAP = {
    "linear_svm_stabilized": "linear_svm_stabilized.joblib",
    "linear_svc": "linear_svc.joblib",
    "poly_svc": "poly_svc.joblib",
    "rbf_svc": "rbf_svc.joblib",
    "one_class_svm": "one_class_svm.joblib",
}


def signed_log1p(X):
    """Signed logarithmic transform required to unpickle frozen Step 20K pipelines."""
    X_arr = np.asarray(X, dtype=np.float64)
    return np.sign(X_arr) * np.log1p(np.abs(X_arr))


def _ensure_signed_log1p_registered() -> None:
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and not hasattr(main_mod, "signed_log1p"):
        setattr(main_mod, "signed_log1p", signed_log1p)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def _finite_float_or_none(value: Any) -> float | None:
    """Convert numeric values to finite float, mapping None/NaN/Inf/-Inf to None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def compute_severity(is_attack: bool, is_anomaly: bool, score: float) -> str:
    if not is_attack and not is_anomaly:
        return "LOW"
    if is_attack and is_anomaly and score >= 1.5:
        return "CRITICAL"
    if is_attack and (score >= 1.0 or is_anomaly):
        return "HIGH"
    if is_attack or is_anomaly:
        return "MEDIUM"
    return "LOW"


class AlertStore:
    """Lightweight SQLite store for suspicious traffic alerts and traffic history."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    flow_id TEXT,
                    source_split TEXT,
                    true_label TEXT,
                    predicted_label TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    decision_score REAL NOT NULL,
                    anomaly_score REAL NOT NULL,
                    is_anomaly INTEGER NOT NULL,
                    severity TEXT NOT NULL,
                    dst_port REAL,
                    flow_duration REAL,
                    flow_bytes_s REAL,
                    flow_packets_s REAL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scan_stats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    total_flows INTEGER NOT NULL,
                    attack_flows INTEGER NOT NULL,
                    anomaly_flows INTEGER NOT NULL,
                    source TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def add_alert(self, record: dict[str, Any]) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO alerts (
                    timestamp, flow_id, source_split, true_label, predicted_label,
                    model_used, decision_score, anomaly_score, is_anomaly, severity,
                    dst_port, flow_duration, flow_bytes_s, flow_packets_s
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["timestamp"],
                    record.get("flow_id"),
                    record.get("source_split", "live"),
                    record.get("true_label"),
                    record["predicted_label"],
                    record["model_used"],
                    float(record["decision_score"]),
                    float(record["anomaly_score"]),
                    int(bool(record["is_anomaly"])),
                    record["severity"],
                    _finite_float_or_none(record.get("dst_port")),
                    _finite_float_or_none(record.get("flow_duration")),
                    _finite_float_or_none(record.get("flow_bytes_s")),
                    _finite_float_or_none(record.get("flow_packets_s")),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def add_scan_stat(self, total: int, attacks: int, anomalies: int, source: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO scan_stats (timestamp, total_flows, attack_flows, anomaly_flows, source)
                VALUES (?, ?, ?, ?, ?)
                """,
                (time.strftime("%Y-%m-%d %H:%M:%S"), int(total), int(attacks), int(anomalies), source),
            )
            conn.commit()

    def get_alerts(self, limit: int = 100, severity: str | None = None) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if severity and severity.upper() != "ALL":
                rows = conn.execute(
                    "SELECT * FROM alerts WHERE severity = ? ORDER BY id DESC LIMIT ?",
                    (severity.upper(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM alerts ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_summary(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            total_alerts = conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
            sev_rows = conn.execute(
                "SELECT severity, COUNT(*) AS cnt FROM alerts GROUP BY severity"
            ).fetchall()
            sev_counts = {r["severity"]: r["cnt"] for r in sev_rows}
            scan_row = conn.execute(
                "SELECT COALESCE(SUM(total_flows),0), COALESCE(SUM(attack_flows),0), COALESCE(SUM(anomaly_flows),0) FROM scan_stats"
            ).fetchone()
            return {
                "total_alerts": int(total_alerts),
                "severity_counts": {
                    "CRITICAL": int(sev_counts.get("CRITICAL", 0)),
                    "HIGH": int(sev_counts.get("HIGH", 0)),
                    "MEDIUM": int(sev_counts.get("MEDIUM", 0)),
                    "LOW": int(sev_counts.get("LOW", 0)),
                },
                "total_flows_scanned": int(scan_row[0]),
                "total_attacks_detected": int(scan_row[1]),
                "total_anomalies_detected": int(scan_row[2]),
            }

    def clear(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM alerts")
            conn.execute("DELETE FROM scan_stats")
            conn.commit()


class IDSService:
    """Loads trained SVM models, preprocessor, and metadata for real-time scoring."""

    def __init__(self) -> None:
        self.alert_store = AlertStore()
        self.preprocessor: dict[str, Any] | None = None
        self.models: dict[str, Any] = {}
        self.model_results: dict[str, Any] = {}
        self.feature_importance: list[dict[str, Any]] = []
        self.dataset_summary: dict[str, Any] = {}
        self.sample_flows: list[dict[str, Any]] = []
        # Step 20K frozen branch (69 raw features, hash-verified, separate from historical path)
        self.frozen_models: dict[str, Any] = {}
        self.frozen_thresholds: dict[str, float] = {}
        self.frozen_hashes: dict[str, str] = {}
        self.frozen_feature_columns: list[str] = []
        self.frozen_decision: dict[str, Any] = {}
        self.frozen_ready: bool = False
        self.ready: bool = False
        self.reload()

    def _load_frozen_models(self) -> bool:
        self.frozen_models = {}
        self.frozen_thresholds = {}
        self.frozen_hashes = {}
        self.frozen_feature_columns = []
        self.frozen_decision = {}
        self.frozen_ready = False

        if not FROZEN_DECISION_PATH.exists() or not FROZEN_OC_META_PATH.exists():
            return False

        _ensure_signed_log1p_registered()
        decision = json.loads(FROZEN_DECISION_PATH.read_text(encoding="utf-8-sig"))
        oc_meta = json.loads(FROZEN_OC_META_PATH.read_text(encoding="utf-8-sig"))
        feat_cols = list(oc_meta["feature_columns"])
        if len(feat_cols) != 69:
            raise RuntimeError(f"Expected 69 frozen feature columns, got {len(feat_cols)}.")

        for item in decision.get("models", []):
            name = item["name"]
            model_path = ROOT / item["frozen_path"]
            if not model_path.exists():
                raise FileNotFoundError(model_path)
            expected_hash = item["sha256"].upper()
            actual_hash = _sha256_file(model_path)
            if actual_hash != expected_hash:
                raise RuntimeError(
                    f"SHA-256 mismatch for frozen model {name}: "
                    f"expected {expected_hash}, got {actual_hash}"
                )
            model = joblib.load(model_path)
            self.frozen_models[name] = model
            self.frozen_thresholds[name] = float(item["threshold"])
            self.frozen_hashes[name] = actual_hash

        self.frozen_feature_columns = feat_cols
        self.frozen_decision = decision
        self.frozen_ready = len(self.frozen_models) == 3
        return self.frozen_ready

    def reload(self) -> bool:
        prep_path = PREP_DIR / "svm_preprocessor.joblib"
        results_path = META_DIR / "model_results.json"
        if not prep_path.exists() or not results_path.exists():
            self.ready = False
            return False

        self.preprocessor = joblib.load(prep_path)
        self.models = {}
        for key, filename in MODEL_FILE_MAP.items():
            p = MODEL_DIR / filename
            if p.exists():
                self.models[key] = joblib.load(p)

        self.model_results = json.loads(results_path.read_text(encoding="utf-8"))
        feat_path = META_DIR / "feature_importance.json"
        if feat_path.exists():
            self.feature_importance = json.loads(feat_path.read_text(encoding="utf-8"))
        ds_path = META_DIR / "dataset_summary.json"
        if ds_path.exists():
            self.dataset_summary = json.loads(ds_path.read_text(encoding="utf-8"))
        sf_path = META_DIR / "sample_flows.json"
        if sf_path.exists():
            self.sample_flows = json.loads(sf_path.read_text(encoding="utf-8"))

        self._load_frozen_models()
        self.ready = bool(self.preprocessor and self.models)
        return self.ready

    def features_dict_to_frozen_array(self, features: dict[str, Any]) -> np.ndarray:
        """Build exact 69-column float64 array for Step 20K frozen pipelines (NaN -> SimpleImputer)."""
        vals = []
        for fname in self.frozen_feature_columns:
            v = features.get(fname, np.nan)
            try:
                fv = float(v)
                if not np.isfinite(fv):
                    fv = np.nan
            except (TypeError, ValueError):
                fv = np.nan
            vals.append(fv)
        return np.array(vals, dtype=np.float64).reshape(1, -1)

    def predict_frozen_single(
        self,
        features: dict[str, Any],
        model_key: str | None = None,
        flow_id: str | None = None,
        source_split: str = "frozen_live",
        true_label: str | None = None,
        log_alert: bool = True,
    ) -> dict[str, Any]:
        """Score a single flow through the 3 hash-verified Step 20K frozen pipelines."""
        if not self.frozen_ready:
            raise RuntimeError("Frozen Step 20K models are not loaded.")

        primary_key = self.frozen_decision.get("primary_model", "primary_linear_kernel_svc")
        chosen_key = (
            model_key
            if model_key in self.frozen_models and model_key != "independent_one_class_svm"
            else primary_key
        )
        X = self.features_dict_to_frozen_array(features)

        primary_score = float(self.frozen_models[chosen_key].decision_function(X).ravel()[0])
        primary_thresh = self.frozen_thresholds[chosen_key]
        is_attack = primary_score > primary_thresh

        oc_raw = float(self.frozen_models["independent_one_class_svm"].decision_function(X).ravel()[0])
        oc_score = -oc_raw
        oc_thresh = self.frozen_thresholds["independent_one_class_svm"]
        is_anomaly = oc_score > oc_thresh

        model_votes = {}
        for name, model in self.frozen_models.items():
            raw = float(model.decision_function(X).ravel()[0])
            score = -raw if name == "independent_one_class_svm" else raw
            thresh = self.frozen_thresholds[name]
            flagged = score > thresh
            model_votes[name] = {
                "label": ("ANOMALY" if flagged else "NORMAL")
                if name == "independent_one_class_svm"
                else ("ATTACK" if flagged else "BENIGN"),
                "score": _finite_float_or_none(round(score, 6)),
                "threshold": _finite_float_or_none(thresh),
                "flagged": bool(flagged),
            }

        severity = compute_severity(is_attack, is_anomaly, primary_score - primary_thresh)
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        result = {
            "timestamp": ts,
            "path": "step20k_frozen",
            "flow_id": flow_id or f"frozen_{int(time.time() * 1000) % 1000000}",
            "source_split": source_split,
            "true_label": true_label,
            "model_used": chosen_key,
            "threshold": _finite_float_or_none(primary_thresh),
            "predicted_label": "ATTACK" if is_attack else "BENIGN",
            "is_attack": bool(is_attack),
            "decision_score": _finite_float_or_none(round(primary_score, 6)),
            "anomaly_score": _finite_float_or_none(round(oc_score, 6)),
            "anomaly_threshold": _finite_float_or_none(oc_thresh),
            "is_anomaly": bool(is_anomaly),
            "severity": severity,
            "model_votes": model_votes,
            "dst_port": _finite_float_or_none(features.get("Destination Port")),
            "flow_duration": _finite_float_or_none(features.get("Flow Duration")),
            "flow_bytes_s": _finite_float_or_none(features.get("Flow Bytes/s")),
            "flow_packets_s": _finite_float_or_none(features.get("Flow Packets/s")),
        }

        if log_alert:
            self.alert_store.add_scan_stat(1, int(is_attack), int(is_anomaly), source_split)
            if is_attack or is_anomaly:
                self.alert_store.add_alert(result)
        return result

    @property
    def best_model_key(self) -> str:
        return self.model_results.get("best_supervised_model", "rbf_svc")

    def transform_raw_matrix(self, X_raw: np.ndarray) -> np.ndarray:
        """Apply exact training-time RobustScaler -> arcsinh -> StandardScaler -> SelectKBest."""
        if not self.preprocessor:
            raise RuntimeError("Preprocessor not loaded.")
        med = self.preprocessor["robust_medians"]
        scale = self.preprocessor["robust_scales"]
        X = np.asarray(X_raw, dtype=np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=1e9, neginf=-1e9)
        X_robust = (X - med) / scale
        X_stab = np.arcsinh(X_robust)
        X_scaled = self.preprocessor["scaler"].transform(X_stab)
        return self.preprocessor["selector"].transform(X_scaled)

    def features_dict_to_array(self, features: dict[str, Any]) -> np.ndarray:
        names = self.preprocessor["feature_names"]
        med = self.preprocessor["robust_medians"]
        vals = []
        for i, fname in enumerate(names):
            v = features.get(fname, med[i])
            try:
                fv = float(v)
                if not np.isfinite(fv):
                    fv = float(med[i])
            except (TypeError, ValueError):
                fv = float(med[i])
            vals.append(fv)
        return np.array(vals, dtype=np.float32).reshape(1, -1)

    def predict_single(
        self,
        features: dict[str, Any],
        model_key: str | None = None,
        flow_id: str | None = None,
        source_split: str = "live",
        true_label: str | None = None,
        log_alert: bool = True,
    ) -> dict[str, Any]:
        if not self.ready:
            raise RuntimeError("Models are not loaded yet.")

        chosen_key = model_key if model_key in self.models and model_key != "one_class_svm" else self.best_model_key
        X_raw = self.features_dict_to_array(features)
        X_sel = self.transform_raw_matrix(X_raw)

        # Primary supervised model prediction
        primary_model = self.models[chosen_key]
        dec_score = float(primary_model.decision_function(X_sel)[0])
        is_attack = dec_score >= 0.0
        predicted_label = "ATTACK" if is_attack else "BENIGN"

        # One-Class SVM anomaly check
        oc_score = 0.0
        is_anomaly = False
        if "one_class_svm" in self.models:
            raw_oc = float(self.models["one_class_svm"].decision_function(X_sel)[0])
            oc_score = -raw_oc
            is_anomaly = raw_oc < 0.0

        # Per-model consensus
        model_votes = {}
        for k, m in self.models.items():
            if k == "one_class_svm":
                r = float(m.decision_function(X_sel)[0])
                model_votes[k] = {
                    "label": "ANOMALY" if r < 0 else "NORMAL",
                    "score": round(-r, 4),
                    "flagged": bool(r < 0),
                }
            else:
                s = float(m.decision_function(X_sel)[0])
                model_votes[k] = {
                    "label": "ATTACK" if s >= 0 else "BENIGN",
                    "score": round(s, 4),
                    "flagged": bool(s >= 0),
                }

        severity = compute_severity(is_attack, is_anomaly, dec_score)
        confidence = float(1.0 / (1.0 + np.exp(-abs(dec_score))))
        ts = time.strftime("%Y-%m-%d %H:%M:%S")

        result = {
            "timestamp": ts,
            "flow_id": flow_id or f"flow_{int(time.time() * 1000) % 1000000}",
            "source_split": source_split,
            "true_label": true_label,
            "model_used": chosen_key,
            "predicted_label": predicted_label,
            "is_attack": is_attack,
            "decision_score": round(dec_score, 4),
            "confidence": round(confidence, 4),
            "is_anomaly": is_anomaly,
            "anomaly_score": round(oc_score, 4),
            "severity": severity,
            "model_votes": model_votes,
            "dst_port": float(features.get("Destination Port", 0.0) or 0.0),
            "flow_duration": float(features.get("Flow Duration", 0.0) or 0.0),
            "flow_bytes_s": float(features.get("Flow Bytes/s", 0.0) or 0.0),
            "flow_packets_s": float(features.get("Flow Packets/s", 0.0) or 0.0),
        }

        if log_alert:
            self.alert_store.add_scan_stat(1, int(is_attack), int(is_anomaly), source_split)
            if is_attack or is_anomaly:
                self.alert_store.add_alert(result)

        return result

    def predict_batch_array(
        self,
        X_raw: np.ndarray,
        model_key: str | None = None,
        source: str = "csv_upload",
        labels: list[str] | None = None,
        max_rows: int = 5000,
    ) -> dict[str, Any]:
        if not self.ready:
            raise RuntimeError("Models are not loaded yet.")

        n = min(len(X_raw), max_rows)
        X_raw = X_raw[:n]
        chosen_key = model_key if model_key in self.models and model_key != "one_class_svm" else self.best_model_key
        X_sel = self.transform_raw_matrix(X_raw)

        primary = self.models[chosen_key]
        dec_scores = primary.decision_function(X_sel)
        attack_flags = dec_scores >= 0.0

        if "one_class_svm" in self.models:
            oc_raw = self.models["one_class_svm"].decision_function(X_sel)
            anomaly_scores = -oc_raw
            anomaly_flags = oc_raw < 0.0
        else:
            anomaly_scores = np.zeros(n, dtype=np.float64)
            anomaly_flags = np.zeros(n, dtype=bool)

        names = self.preprocessor["feature_names"]
        idx_port = names.index("Destination Port")
        idx_dur = names.index("Flow Duration")
        idx_bps = names.index("Flow Bytes/s")
        idx_pps = names.index("Flow Packets/s")

        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        preview = []
        alerts_logged = 0
        sev_counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}

        for i in range(n):
            is_att = bool(attack_flags[i])
            is_ano = bool(anomaly_flags[i])
            dscore = float(dec_scores[i])
            ascore = float(anomaly_scores[i])
            sev = compute_severity(is_att, is_ano, dscore)
            sev_counts[sev] += 1

            row_rec = {
                "timestamp": ts,
                "flow_id": f"{source}_{i+1:04d}",
                "source_split": source,
                "true_label": labels[i] if labels and i < len(labels) else None,
                "model_used": chosen_key,
                "predicted_label": "ATTACK" if is_att else "BENIGN",
                "decision_score": round(dscore, 4),
                "anomaly_score": round(ascore, 4),
                "is_anomaly": is_ano,
                "severity": sev,
                "dst_port": float(X_raw[i, idx_port]),
                "flow_duration": float(X_raw[i, idx_dur]),
                "flow_bytes_s": float(X_raw[i, idx_bps]),
                "flow_packets_s": float(X_raw[i, idx_pps]),
            }
            if len(preview) < 100:
                preview.append(row_rec)
            if (is_att or is_ano) and alerts_logged < 50:
                self.alert_store.add_alert(row_rec)
                alerts_logged += 1

        attacks = int(np.sum(attack_flags))
        anomalies = int(np.sum(anomaly_flags))
        self.alert_store.add_scan_stat(n, attacks, anomalies, source)

        return {
            "model_used": chosen_key,
            "total_flows": int(n),
            "attack_flows": attacks,
            "benign_flows": int(n - attacks),
            "anomaly_flows": anomalies,
            "attack_rate": round(attacks / n, 4) if n else 0.0,
            "severity_counts": sev_counts,
            "alerts_logged": alerts_logged,
            "preview": preview,
        }
