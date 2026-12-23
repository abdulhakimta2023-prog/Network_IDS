"""Authorized live network traffic monitoring service (Step 4B-6).

Privacy & safety guarantees:
  - Extracts header metadata only via OfflineReplayRunner._packet_to_observation().
    Raw Scapy packets and payload bytes are discarded immediately inside the
    capture callback and never enter the queue, logs, or memory buffers.
  - Bounded queue with non-blocking enqueue and explicit drop counters.
  - Explicit start() / stop() controls; never auto-starts on FastAPI boot.
  - Reuses the already-loaded IDSService singleton (zero duplicate model loads).
  - Defaults log_alerts=False so test captures do not pollute alerts.db unless
    the operator explicitly enables alert logging.
"""

from __future__ import annotations

import ctypes
import os
import queue
import threading
import time
from collections import deque
from typing import Any

from backend.app.services.cic_feature_extractor import CICFeatureExtractor
from backend.app.services.flow_builder import FlowBuilder, FlowRecord, PacketObservation
from backend.app.services.inference import IDSService
from backend.app.services.offline_replay import (
    DEFAULT_SCHEMA_PATH,
    OfflineReplayRunner,
    SUPPORTED_MODEL_KEYS,
)


def is_process_admin() -> bool:
    """Return True if the current process has Administrator privileges on Windows."""
    if os.name == "nt":
        try:
            return bool(ctypes.windll.shell32.IsUserAnAdmin())
        except Exception:
            return False
    return hasattr(os, "geteuid") and os.geteuid() == 0


def list_capture_interfaces() -> dict[str, Any]:
    """List interfaces visible to Scapy/Npcap without modifying any adapter."""
    admin = is_process_admin()
    interfaces: list[dict[str, Any]] = []
    note: str | None = None

    try:
        import scapy.all  # noqa: F401  # register Windows/Npcap interface provider
        from scapy.interfaces import get_working_ifaces

        for iface in get_working_ifaces():
            interfaces.append(
                {
                    "name": str(getattr(iface, "name", "")),
                    "description": str(getattr(iface, "description", "")),
                    "ip": str(getattr(iface, "ip", "")),
                }
            )
    except Exception as exc:
        note = f"Unable to enumerate Scapy interfaces: {exc}"

    if not interfaces and os.name == "nt" and not admin:
        note = (
            "No capture interfaces visible in non-Administrator shell. "
            "Npcap was restricted to Administrators — start Uvicorn from an "
            "elevated (Administrator) PowerShell for live capture."
        )

    return {
        "is_admin": admin,
        "count": len(interfaces),
        "interfaces": interfaces,
        "note": note,
    }


class LiveMonitor:
    """Thread-safe authorized live capture engine feeding the frozen Step 20K pipeline."""

    def __init__(
        self,
        ids_service: IDSService,
        *,
        max_queue_size: int = 2048,
        max_recent_results: int = 200,
        idle_timeout_us: int = 120_000_000,
        expire_interval_seconds: float = 1.0,
        feature_extractor: CICFeatureExtractor | None = None,
    ) -> None:
        if max_queue_size <= 0:
            raise ValueError("max_queue_size must be positive.")
        if max_recent_results <= 0:
            raise ValueError("max_recent_results must be positive.")
        if idle_timeout_us <= 0:
            raise ValueError("idle_timeout_us must be positive.")

        self.ids_service = ids_service
        self.max_queue_size = max_queue_size
        self.idle_timeout_us = idle_timeout_us
        self.expire_interval_seconds = expire_interval_seconds
        self.feature_extractor = (
            feature_extractor
            if feature_extractor is not None
            else CICFeatureExtractor(DEFAULT_SCHEMA_PATH)
        )

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._queue: queue.Queue[PacketObservation] = queue.Queue(maxsize=max_queue_size)
        self._recent: deque[dict[str, Any]] = deque(maxlen=max_recent_results)
        self._flow_builder = FlowBuilder(idle_timeout_us=idle_timeout_us)

        self._sniffer: Any = None
        self._worker: threading.Thread | None = None

        self._running = False
        self._interface: str | None = None
        self._bpf_filter: str | None = None
        self._model_key = "primary_linear_kernel_svc"
        self._log_alerts = False
        self._started_at: str | None = None
        self._stopped_at: str | None = None
        self._last_error: str | None = None

        self._stats: dict[str, int] = self._empty_stats()

    @staticmethod
    def _empty_stats() -> dict[str, int]:
        return {
            "captured_packets": 0,
            "unsupported_packets": 0,
            "enqueued_packets": 0,
            "dropped_packets": 0,
            "out_of_order_packets": 0,
            "processed_flows": 0,
            "attack_flows": 0,
            "anomaly_flows": 0,
            "error_count": 0,
        }

    def enqueue_observation(self, observation: PacketObservation) -> bool:
        """Enqueue metadata-only observation without blocking; count drops when full."""
        if not isinstance(observation, PacketObservation):
            raise TypeError(
                f"Expected PacketObservation, got {type(observation).__name__}."
            )
        try:
            self._queue.put_nowait(observation)
            with self._lock:
                self._stats["enqueued_packets"] += 1
            return True
        except queue.Full:
            with self._lock:
                self._stats["dropped_packets"] += 1
            return False

    def _on_scapy_packet(self, packet: Any) -> None:
        """Extract metadata immediately and discard the raw Scapy packet/payload."""
        with self._lock:
            self._stats["captured_packets"] += 1
        try:
            obs = OfflineReplayRunner._packet_to_observation(packet)
            if obs is None:
                with self._lock:
                    self._stats["unsupported_packets"] += 1
                return
            self.enqueue_observation(obs)
        except Exception as exc:
            with self._lock:
                self._stats["error_count"] += 1
                self._last_error = f"Packet parse error: {exc}"

    def _score_and_record(self, flow: FlowRecord) -> None:
        try:
            features = self.feature_extractor.extract(flow)
            self.feature_extractor.validate(features)
            pred = self.ids_service.predict_frozen_single(
                features,
                model_key=self._model_key,
                flow_id=flow.flow_id,
                source_split="live_capture",
                true_label=None,
                log_alert=self._log_alerts,
            )
            record = {
                "flow_id": flow.flow_id,
                "src_ip": flow.src_ip,
                "dst_ip": flow.dst_ip,
                "src_port": flow.src_port,
                "dst_port": flow.dst_port,
                "protocol": flow.protocol,
                "total_packets": flow.total_packets,
                "duration_us": flow.duration_us,
                "prediction": pred,
            }
            with self._lock:
                self._recent.appendleft(record)
                self._stats["processed_flows"] += 1
                if pred.get("is_attack"):
                    self._stats["attack_flows"] += 1
                if pred.get("is_anomaly"):
                    self._stats["anomaly_flows"] += 1
        except Exception as exc:
            with self._lock:
                self._stats["error_count"] += 1
                self._last_error = f"Flow scoring error: {exc}"

    def _worker_loop(self) -> None:
        last_expire = time.monotonic()
        while not self._stop_event.is_set() or not self._queue.empty():
            try:
                obs = self._queue.get(timeout=0.25)
            except queue.Empty:
                obs = None

            if obs is not None:
                try:
                    completed = self._flow_builder.add_packet(obs)
                    for flow in completed:
                        self._score_and_record(flow)
                except ValueError:
                    with self._lock:
                        self._stats["out_of_order_packets"] += 1
                except Exception as exc:
                    with self._lock:
                        self._stats["error_count"] += 1
                        self._last_error = f"Flow builder error: {exc}"
                finally:
                    self._queue.task_done()

            now_mono = time.monotonic()
            if (now_mono - last_expire) >= self.expire_interval_seconds:
                now_us = int(time.time() * 1_000_000)
                for flow in self._flow_builder.expire(now_us):
                    self._score_and_record(flow)
                last_expire = now_mono

        # Final flush of remaining active flows upon graceful stop
        for flow in self._flow_builder.flush():
            self._score_and_record(flow)

    def start_worker_only(
        self,
        *,
        model_key: str = "primary_linear_kernel_svc",
        idle_timeout_us: int | None = None,
        log_alerts: bool = False,
        label: str = "synthetic_worker",
    ) -> dict[str, Any]:
        """Start the queue->FlowBuilder->IDS worker without opening a live NIC (for tests)."""
        if model_key not in SUPPORTED_MODEL_KEYS or model_key == "independent_one_class_svm":
            raise ValueError(
                "model_key must be 'primary_linear_kernel_svc' or 'secondary_linear_svm'."
            )
        with self._lock:
            if self._running:
                raise RuntimeError("Live monitor is already running.")
            self._stats = self._empty_stats()
            self._recent.clear()
            self._queue = queue.Queue(maxsize=self.max_queue_size)
            self._flow_builder = FlowBuilder(
                idle_timeout_us=idle_timeout_us or self.idle_timeout_us
            )
            self._stop_event.clear()
            self._model_key = model_key
            self._log_alerts = bool(log_alerts)
            self._interface = label
            self._bpf_filter = None
            self._last_error = None
            self._started_at = time.strftime("%Y-%m-%d %H:%M:%S")
            self._stopped_at = None
            self._worker = threading.Thread(
                target=self._worker_loop, name="LiveMonitorWorker", daemon=True
            )
            self._running = True
            self._worker.start()
        return self.status()

    def start(
        self,
        interface: str,
        *,
        model_key: str = "primary_linear_kernel_svc",
        idle_timeout_seconds: int = 120,
        bpf_filter: str = "ip or ip6",
        log_alerts: bool = False,
    ) -> dict[str, Any]:
        """Start authorized live capture on the specified interface using Scapy AsyncSniffer."""
        if not interface or not interface.strip():
            raise ValueError("interface is required.")
        if idle_timeout_seconds <= 0:
            raise ValueError("idle_timeout_seconds must be positive.")
        if model_key not in SUPPORTED_MODEL_KEYS or model_key == "independent_one_class_svm":
            raise ValueError(
                "model_key must be 'primary_linear_kernel_svc' or 'secondary_linear_svm'."
            )
        if not getattr(self.ids_service, "frozen_ready", False):
            raise RuntimeError("Frozen Step 20K models are not ready.")

        iface_info = list_capture_interfaces()
        if not iface_info["is_admin"] and os.name == "nt" and iface_info["count"] == 0:
            raise PermissionError(iface_info["note"] or "Administrator privileges required for Npcap.")

        try:
            from scapy.sendrecv import AsyncSniffer
        except ImportError as exc:
            raise RuntimeError("Scapy is required for live capture.") from exc

        self.start_worker_only(
            model_key=model_key,
            idle_timeout_us=idle_timeout_seconds * 1_000_000,
            log_alerts=log_alerts,
            label=interface.strip(),
        )
        with self._lock:
            self._bpf_filter = bpf_filter

        try:
            # store=False ensures Scapy retains zero packets in memory
            sniffer = AsyncSniffer(
                iface=interface.strip(),
                filter=bpf_filter,
                prn=self._on_scapy_packet,
                store=False,
            )
            sniffer.start()
            with self._lock:
                self._sniffer = sniffer
        except Exception as exc:
            with self._lock:
                self._last_error = f"Sniffer failed to start: {exc}"
            self.stop()
            raise RuntimeError(f"Failed to start live capture on {interface!r}: {exc}") from exc

        return self.status()

    def stop(self, timeout_seconds: float = 10.0) -> dict[str, Any]:
        """Stop capture cleanly, drain bounded queue, flush active flows, join worker."""
        with self._lock:
            sniffer = self._sniffer
            worker = self._worker
            self._sniffer = None
            self._stop_event.set()

        if sniffer is not None:
            try:
                sniffer.stop()
            except Exception as exc:
                with self._lock:
                    self._last_error = f"Sniffer stop warning: {exc}"

        if worker is not None:
            worker.join(timeout=timeout_seconds)

        with self._lock:
            self._worker = None
            self._running = False
            self._stopped_at = time.strftime("%Y-%m-%d %H:%M:%S")

        return self.status()

    def status(self) -> dict[str, Any]:
        """Return live monitor state, configuration, and packet/flow/drop counters."""
        with self._lock:
            return {
                "running": self._running,
                "interface": self._interface,
                "bpf_filter": self._bpf_filter,
                "model_key": self._model_key,
                "log_alerts": self._log_alerts,
                "payload_retained": False,
                "queue_capacity": self.max_queue_size,
                "queue_depth": self._queue.qsize(),
                "active_flows": self._flow_builder.active_flow_count,
                "started_at": self._started_at,
                "stopped_at": self._stopped_at,
                "last_error": self._last_error,
                "is_admin": is_process_admin(),
                "stats": dict(self._stats),
            }

    def get_results(
        self,
        *,
        limit: int = 50,
        only_flagged: bool = False,
    ) -> list[dict[str, Any]]:
        """Return recent classified flow records (newest first)."""
        with self._lock:
            items = list(self._recent)
        if only_flagged:
            items = [
                r for r in items
                if r["prediction"].get("is_attack") or r["prediction"].get("is_anomaly")
            ]
        return items[:limit]
