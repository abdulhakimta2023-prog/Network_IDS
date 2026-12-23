"""Deterministic unit & API tests for LiveMonitor and /api/live/* (Step 4B-6)."""

import time
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.flow_builder import PacketObservation
from backend.app.services.live_monitor import LiveMonitor


class _FakeIDS:
    def __init__(self, frozen_ready: bool = True):
        self.frozen_ready = frozen_ready
        self.calls = []

    def predict_frozen_single(self, features, **kwargs):
        self.calls.append({"features": features, **kwargs})
        return {
            "path": "step20k_frozen",
            "flow_id": kwargs.get("flow_id"),
            "model_used": kwargs.get("model_key"),
            "predicted_label": "BENIGN",
            "is_attack": False,
            "is_anomaly": False,
            "severity": "LOW",
        }


def _pkt(ts_us: int, src: str = "192.0.2.10", dst: str = "198.51.100.20", sport: int = 50000, dport: int = 443, flags: int = 0x02) -> PacketObservation:
    return PacketObservation(
        timestamp_us=ts_us,
        src_ip=src,
        dst_ip=dst,
        src_port=sport,
        dst_port=dport,
        protocol=6,
        packet_length=60,
        header_length=20,
        tcp_flags=flags,
        tcp_window=64240,
        payload_length=20,
    )


def test_live_monitor_starts_idle_and_does_not_retain_payloads():
    mon = LiveMonitor(ids_service=_FakeIDS())
    st = mon.status()
    assert st["running"] is False
    assert st["payload_retained"] is False
    assert st["log_alerts"] is False
    assert st["stats"]["captured_packets"] == 0


def test_worker_processes_bidirectional_flow_and_flushes_on_stop():
    fake = _FakeIDS()
    mon = LiveMonitor(ids_service=fake, max_queue_size=16, expire_interval_seconds=60.0)
    mon.start_worker_only(log_alerts=False, label="unit_test")

    assert mon.enqueue_observation(_pkt(1_000_000)) is True
    assert mon.enqueue_observation(_pkt(1_100_000, src="198.51.100.20", dst="192.0.2.10", sport=443, dport=50000, flags=0x12)) is True

    # Allow worker to drain before stopping
    time.sleep(0.1)
    st = mon.stop()

    assert st["running"] is False
    assert st["stats"]["enqueued_packets"] == 2
    assert st["stats"]["dropped_packets"] == 0
    assert st["stats"]["processed_flows"] == 1
    assert st["active_flows"] == 0
    assert len(fake.calls) == 1
    assert len(fake.calls[0]["features"]) == 69
    assert fake.calls[0]["log_alert"] is False

    results = mon.get_results(limit=10)
    assert len(results) == 1
    assert results[0]["total_packets"] == 2
    assert results[0]["duration_us"] == 100_000


def test_bounded_queue_drops_when_full():
    mon = LiveMonitor(ids_service=_FakeIDS(), max_queue_size=2)
    assert mon.enqueue_observation(_pkt(1_000_000)) is True
    assert mon.enqueue_observation(_pkt(1_001_000)) is True
    assert mon.enqueue_observation(_pkt(1_002_000)) is False
    st = mon.status()
    assert st["stats"]["enqueued_packets"] == 2
    assert st["stats"]["dropped_packets"] == 1
    assert st["queue_depth"] == 2


def test_out_of_order_packet_counted_without_crashing_worker():
    fake = _FakeIDS()
    mon = LiveMonitor(ids_service=fake, max_queue_size=16, expire_interval_seconds=60.0)
    mon.start_worker_only(log_alerts=False, label="ooo_test")

    mon.enqueue_observation(_pkt(2_000_000))
    mon.enqueue_observation(_pkt(1_000_000))  # earlier timestamp -> out of order
    time.sleep(0.1)
    st = mon.stop()

    assert st["stats"]["out_of_order_packets"] == 1
    assert st["stats"]["processed_flows"] == 1
    assert st["stats"]["error_count"] == 0


def test_live_monitor_rejects_invalid_model_and_non_observation():
    mon = LiveMonitor(ids_service=_FakeIDS())
    with pytest.raises(ValueError, match="model_key"):
        mon.start_worker_only(model_key="independent_one_class_svm")
    with pytest.raises(TypeError, match="PacketObservation"):
        mon.enqueue_observation({"raw": b"not-allowed"})  # type: ignore[arg-type]


def test_live_api_routes_status_interfaces_results_and_validation():
    client = TestClient(app)

    r_status = client.get("/api/live/status")
    assert r_status.status_code == 200
    assert r_status.json()["running"] is False
    assert r_status.json()["payload_retained"] is False

    r_ifaces = client.get("/api/live/interfaces")
    assert r_ifaces.status_code == 200
    assert "interfaces" in r_ifaces.json()
    assert "is_admin" in r_ifaces.json()

    r_results = client.get("/api/live/results?limit=10")
    assert r_results.status_code == 200
    assert "results" in r_results.json()

    r_bad = client.post("/api/live/start", json={"interface": "Wi-Fi", "model_key": "bad_model"})
    assert r_bad.status_code == 400


def test_zero_duration_flow_preserves_nan_for_imputer_and_sanitizes_json_log_false(tmp_path):
    """Zero-duration flows keep NaN in model input array but emit null (not 0.0 / 500) in JSON."""
    import json
    import math
    import numpy as np
    from fastapi import FastAPI
    from backend.app.main import ids_service
    from backend.app.routes.live import create_live_router

    # Verify NaN stays NaN in the frozen model input vector for SimpleImputer
    sample_feats = {col: 0.0 for col in ids_service.frozen_feature_columns}
    sample_feats["Destination Port"] = 443.0
    sample_feats["Flow Duration"] = 0.0
    sample_feats["Flow Bytes/s"] = float("nan")
    sample_feats["Flow Packets/s"] = float("inf")
    X = ids_service.features_dict_to_frozen_array(sample_feats)
    bytes_idx = ids_service.frozen_feature_columns.index("Flow Bytes/s")
    pkts_idx = ids_service.frozen_feature_columns.index("Flow Packets/s")
    assert math.isnan(float(X[0, bytes_idx]))
    assert math.isnan(float(X[0, pkts_idx]))

    # Verify single-packet zero-duration flow through LiveMonitor -> /api/live/results
    mon = LiveMonitor(ids_service=ids_service, max_queue_size=16, expire_interval_seconds=60.0)
    mon.start_worker_only(log_alerts=False, label="zero_dur_false")
    mon.enqueue_observation(_pkt(5_000_000))
    time.sleep(0.1)
    st = mon.stop()
    assert st["stats"]["processed_flows"] == 1
    assert st["stats"]["error_count"] == 0

    local_app = FastAPI()
    local_app.include_router(create_live_router(mon))
    client = TestClient(local_app)
    resp = client.get("/api/live/results?limit=10")
    assert resp.status_code == 200
    payload = json.loads(resp.text, parse_constant=lambda c: (_ for _ in ()).throw(AssertionError(f"Non-JSON constant: {c}")))
    pred = payload["results"][0]["prediction"]
    assert pred["flow_duration"] == 0.0
    assert pred["flow_bytes_s"] is None
    assert pred["flow_packets_s"] is None
    assert pred["dst_port"] == 443.0


def test_zero_duration_flow_with_log_alerts_true_stores_sql_null(tmp_path):
    """log_alerts=True on zero-duration / non-finite rates stores NULL in SQLite and returns valid JSON."""
    import json
    from fastapi import FastAPI
    from backend.app.main import ids_service
    from backend.app.routes.live import create_live_router
    from backend.app.services.inference import AlertStore

    temp_db = tmp_path / "alerts_test.db"
    orig_store = ids_service.alert_store
    ids_service.alert_store = AlertStore(db_path=temp_db)
    try:
        # Directly exercise AlertStore with None, NaN, +Inf, -Inf
        row_id = ids_service.alert_store.add_alert(
            {
                "timestamp": "2026-12-23 00:00:00",
                "flow_id": "nonfinite_direct",
                "source_split": "unit_test",
                "predicted_label": "ATTACK",
                "model_used": "primary_linear_kernel_svc",
                "decision_score": 1.25,
                "anomaly_score": 0.5,
                "is_anomaly": True,
                "severity": "HIGH",
                "dst_port": float("nan"),
                "flow_duration": float("inf"),
                "flow_bytes_s": float("-inf"),
                "flow_packets_s": None,
            }
        )
        assert row_id >= 1
        stored = ids_service.alert_store.get_alerts(limit=5)[0]
        assert stored["dst_port"] is None
        assert stored["flow_duration"] is None
        assert stored["flow_bytes_s"] is None
        assert stored["flow_packets_s"] is None

        # Also run a zero-duration flow through LiveMonitor with log_alerts=True
        mon = LiveMonitor(ids_service=ids_service, max_queue_size=16, expire_interval_seconds=60.0)
        mon.start_worker_only(log_alerts=True, label="zero_dur_true")
        mon.enqueue_observation(_pkt(9_000_000))
        time.sleep(0.1)
        st = mon.stop()
        assert st["stats"]["processed_flows"] == 1
        assert st["stats"]["error_count"] == 0

        local_app = FastAPI()
        local_app.include_router(create_live_router(mon))
        resp = TestClient(local_app).get("/api/live/results?limit=10")
        assert resp.status_code == 200
        payload = json.loads(resp.text, parse_constant=lambda c: (_ for _ in ()).throw(AssertionError(f"Non-JSON constant: {c}")))
        pred = payload["results"][0]["prediction"]
        assert pred["flow_bytes_s"] is None
        assert pred["flow_packets_s"] is None
        assert ids_service.alert_store.get_summary()["total_flows_scanned"] == 1
        # If flagged, alert row must store SQL NULL rather than failing or writing 0.0
        for a in ids_service.alert_store.get_alerts(limit=5):
            if a["flow_id"] == pred["flow_id"]:
                assert a["flow_bytes_s"] is None
                assert a["flow_packets_s"] is None
    finally:
        ids_service.alert_store = orig_store


def test_live_results_route_sanitizes_raw_nonfinite_in_memory_records():
    """Defensive sanitizer prevents HTTP 500 even if an in-memory record contains NaN/Inf."""
    import json
    from fastapi import FastAPI
    from backend.app.routes.live import create_live_router

    mon = LiveMonitor(ids_service=_FakeIDS())
    mon._recent.appendleft(
        {
            "flow_id": "raw_bad",
            "src_ip": "192.0.2.1",
            "dst_ip": "198.51.100.2",
            "src_port": 1234,
            "dst_port": 80,
            "protocol": 6,
            "total_packets": 1,
            "duration_us": 0,
            "prediction": {
                "predicted_label": "BENIGN",
                "is_attack": False,
                "is_anomaly": False,
                "severity": "LOW",
                "flow_bytes_s": float("nan"),
                "flow_packets_s": float("inf"),
                "decision_score": float("-inf"),
            },
        }
    )
    local_app = FastAPI()
    local_app.include_router(create_live_router(mon))
    resp = TestClient(local_app).get("/api/live/results?limit=5")
    assert resp.status_code == 200
    payload = json.loads(resp.text, parse_constant=lambda c: (_ for _ in ()).throw(AssertionError(f"Non-JSON constant: {c}")))
    pred = payload["results"][0]["prediction"]
    assert pred["flow_bytes_s"] is None
    assert pred["flow_packets_s"] is None
    assert pred["decision_score"] is None
