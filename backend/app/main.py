"""FastAPI backend for the Intelligent Network Intrusion Detection System."""

from __future__ import annotations

import io
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.app.routes.live import create_live_router
from backend.app.services.ai_security_analyst import (
    AIAnalystUnavailable,
    AISecurityAnalyst,
)
from backend.app.services.inference import IDSService
from backend.app.services.live_monitor import LiveMonitor

ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = ROOT / "frontend"
FIG_DIR = ROOT / "reports/figures"

app = FastAPI(
    title="Intelligent Network IDS — SVM Security Monitoring API",
    description="Support Vector Machine intrusion detection and One-Class SVM anomaly monitoring on CIC-IDS2017.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ids_service = IDSService()
ai_analyst = AISecurityAnalyst()
live_monitor = LiveMonitor(ids_service=ids_service)
app.include_router(create_live_router(live_monitor))

if FIG_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIG_DIR)), name="figures")
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


class PredictRequest(BaseModel):
    features: dict[str, Any]
    model_key: str | None = Field(default=None, description="Optional SVM model key")
    flow_id: str | None = None
    source_split: str = "live"
    true_label: str | None = None


class SimulateRequest(BaseModel):
    count: int = Field(default=12, ge=1, le=50)
    model_key: str | None = None


class AIAnalyzeRequest(BaseModel):
    prediction: dict[str, Any]


@app.get("/", include_in_schema=False)
def serve_dashboard():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"message": "Dashboard UI not built yet.", "api_docs": "/docs"})
    return FileResponse(str(index_path))


@app.get("/api/health")
def health():
    return {
        "status": "ok" if ids_service.ready else "initializing",
        "models_loaded": list(ids_service.models.keys()),
        "frozen_ready": ids_service.frozen_ready,
        "frozen_models_loaded": list(ids_service.frozen_models.keys()),
        "best_model": ids_service.best_model_key if ids_service.ready else None,
        "sample_flows": len(ids_service.sample_flows),
    }


@app.get("/api/frozen/status")
def frozen_status():
    return {
        "ready": ids_service.frozen_ready,
        "feature_count": len(ids_service.frozen_feature_columns),
        "primary_model": ids_service.frozen_decision.get("primary_model"),
        "secondary_model": ids_service.frozen_decision.get("secondary_model"),
        "independent_anomaly_model": ids_service.frozen_decision.get("independent_anomaly_model"),
        "threshold_origin": ids_service.frozen_decision.get("threshold_origin"),
        "thresholds": ids_service.frozen_thresholds,
        "sha256_verified": ids_service.frozen_hashes,
    }


@app.post("/api/frozen/predict")
def predict_frozen_flow(req: PredictRequest):
    if not ids_service.frozen_ready:
        raise HTTPException(status_code=503, detail="Frozen Step 20K models are not ready.")
    try:
        return ids_service.predict_frozen_single(
            features=req.features,
            model_key=req.model_key,
            flow_id=req.flow_id,
            source_split=req.source_split,
            true_label=req.true_label,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/reload")
def reload_artifacts():
    ok = ids_service.reload()
    return {"reloaded": ok, "models_loaded": list(ids_service.models.keys())}


@app.get("/api/overview")
def get_overview():
    if not ids_service.ready:
        raise HTTPException(status_code=503, detail="Models are not ready yet.")
    best_key = ids_service.best_model_key
    best_info = ids_service.model_results["models"][best_key]
    oc_info = ids_service.model_results["models"].get("one_class_svm")
    return {
        "dataset": ids_service.dataset_summary,
        "best_model_key": best_key,
        "best_model_name": best_info["display_name"],
        "best_model_params": best_info.get("best_params", {}),
        "best_model_metrics": best_info["metrics"],
        "ocsvm_metrics": oc_info["metrics"] if oc_info else None,
        "monitoring": ids_service.alert_store.get_summary(),
        "models_available": [
            {"key": k, "name": v["display_name"], "type": v["type"], "kernel": v["kernel"]}
            for k, v in ids_service.model_results["models"].items()
            if k in ids_service.models
        ],
    }


@app.get("/api/models")
def get_models():
    if not ids_service.ready:
        raise HTTPException(status_code=503, detail="Models are not ready yet.")
    return ids_service.model_results


@app.get("/api/features")
def get_features(top: int = Query(default=30, ge=5, le=67)):
    if not ids_service.ready:
        raise HTTPException(status_code=503, detail="Models are not ready yet.")
    return {
        "total_features": len(ids_service.feature_importance),
        "selected_count": ids_service.model_results.get("feature_count_selected", 30),
        "features": ids_service.feature_importance[:top],
        "all_feature_names": ids_service.preprocessor["feature_names"],
        "selected_feature_names": ids_service.preprocessor["selected_features"],
    }


@app.get("/api/samples")
def get_samples():
    if not ids_service.ready:
        raise HTTPException(status_code=503, detail="Models are not ready yet.")
    return {"samples": ids_service.sample_flows}


@app.post("/api/predict")
def predict_flow(req: PredictRequest):
    if not ids_service.ready:
        raise HTTPException(status_code=503, detail="Models are not ready yet.")
    try:
        return ids_service.predict_single(
            features=req.features,
            model_key=req.model_key,
            flow_id=req.flow_id,
            source_split=req.source_split,
            true_label=req.true_label,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/predict/batch")
async def predict_batch(
    file: UploadFile = File(...),
    model_key: str | None = Query(default=None),
):
    if not ids_service.ready:
        raise HTTPException(status_code=503, detail="Models are not ready yet.")
    try:
        raw = await file.read()
        df = pd.read_csv(io.BytesIO(raw), low_memory=False)
        df.columns = [c.strip() for c in df.columns]

        labels = None
        for lcol in ("Label", "label"):
            if lcol in df.columns:
                labels = df[lcol].astype(str).str.replace("\ufffd", "-", regex=False).tolist()
                break

        names = ids_service.preprocessor["feature_names"]
        med = ids_service.preprocessor["robust_medians"]
        cols = []
        for i, fname in enumerate(names):
            if fname in df.columns:
                series = pd.to_numeric(df[fname], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(float(med[i]))
                cols.append(series.to_numpy(dtype=np.float32))
            else:
                cols.append(np.full(len(df), float(med[i]), dtype=np.float32))
        X_raw = np.column_stack(cols)
        return ids_service.predict_batch_array(
            X_raw,
            model_key=model_key,
            source=f"csv:{file.filename}",
            labels=labels,
            max_rows=5000,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc


@app.post("/api/simulate")
def simulate_traffic(req: SimulateRequest):
    if not ids_service.ready or not ids_service.sample_flows:
        raise HTTPException(status_code=503, detail="Sample flows not available.")
    chosen = random.sample(ids_service.sample_flows, k=min(req.count, len(ids_service.sample_flows)))
    results = []
    for sample in chosen:
        res = ids_service.predict_single(
            features=sample["features"],
            model_key=req.model_key,
            flow_id=sample["id"],
            source_split=f"sim:{sample['split']}",
            true_label=sample["true_label"],
            log_alert=True,
        )
        results.append(res)
    return {
        "processed": len(results),
        "attacks": sum(1 for r in results if r["is_attack"]),
        "anomalies": sum(1 for r in results if r["is_anomaly"]),
        "results": results,
    }


@app.get("/api/alerts")
def get_alerts(
    limit: int = Query(default=100, ge=1, le=500),
    severity: str | None = Query(default=None),
):
    return {
        "summary": ids_service.alert_store.get_summary(),
        "alerts": ids_service.alert_store.get_alerts(limit=limit, severity=severity),
    }


@app.delete("/api/alerts")
def clear_alerts():
    ids_service.alert_store.clear()
    return {"cleared": True}


@app.get("/api/ai/status")
def ai_analyst_status():
    return ai_analyst.status()


@app.post("/api/ai/analyze")
def ai_analyst_analyze(req: AIAnalyzeRequest):
    try:
        return ai_analyst.analyze(req.prediction)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except AIAnalystUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
