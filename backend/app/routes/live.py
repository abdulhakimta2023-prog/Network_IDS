"""Isolated FastAPI router for authorized live network monitoring (/api/live/*)."""

from __future__ import annotations

import math
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from backend.app.services.live_monitor import LiveMonitor, list_capture_interfaces


def _sanitize_json(value: Any) -> Any:
    """Recursively replace non-finite floats (NaN, Inf, -Inf) with None for valid JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json(v) for v in value]
    if isinstance(value, tuple):
        return [_sanitize_json(v) for v in value]
    return value


class LiveStartRequest(BaseModel):
    interface: str = Field(..., min_length=1, description="Authorized capture interface name (e.g. 'Wi-Fi')")
    model_key: str = Field(default="primary_linear_kernel_svc")
    idle_timeout_seconds: int = Field(default=120, ge=1, le=600)
    bpf_filter: str = Field(default="ip or ip6")
    log_alerts: bool = Field(default=False, description="When false, does not write to alerts.db")


def create_live_router(monitor: LiveMonitor) -> APIRouter:
    router = APIRouter(prefix="/api/live", tags=["live-monitoring"])

    @router.get("/interfaces")
    def get_interfaces():
        return list_capture_interfaces()

    @router.get("/status")
    def get_status():
        return monitor.status()

    @router.post("/start")
    def start_monitoring(req: LiveStartRequest):
        if monitor.status()["running"]:
            raise HTTPException(status_code=409, detail="Live monitor is already running.")
        try:
            return monitor.start(
                interface=req.interface,
                model_key=req.model_key,
                idle_timeout_seconds=req.idle_timeout_seconds,
                bpf_filter=req.bpf_filter,
                log_alerts=req.log_alerts,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @router.post("/stop")
    def stop_monitoring():
        return monitor.stop()

    @router.get("/results")
    def get_results(
        limit: int = Query(default=50, ge=1, le=200),
        only_flagged: bool = Query(default=False),
    ):
        return _sanitize_json(
            {
                "status": monitor.status(),
                "results": monitor.get_results(limit=limit, only_flagged=only_flagged),
            }
        )

    return router
