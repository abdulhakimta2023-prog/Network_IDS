"""Automated API verification tests for the Intelligent Network IDS."""

from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_health_endpoint():
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert len(data["models_loaded"]) >= 4


def test_dashboard_and_static_assets():
    r = client.get("/")
    assert r.status_code == 200
    assert "Intelligent Network Intrusion Detection System" in r.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_overview_models_and_features():
    assert client.get("/api/overview").status_code == 200
    models_resp = client.get("/api/models")
    assert models_resp.status_code == 200
    assert "models" in models_resp.json()
    feat_resp = client.get("/api/features?top=10")
    assert feat_resp.status_code == 200
    assert len(feat_resp.json()["features"]) == 10


def test_samples_and_single_prediction():
    s_resp = client.get("/api/samples")
    assert s_resp.status_code == 200
    samples = s_resp.json()["samples"]
    assert len(samples) > 0

    sample = samples[0]
    p_resp = client.post(
        "/api/predict",
        json={
            "features": sample["features"],
            "flow_id": f"pytest_{sample['id']}",
            "source_split": "pytest",
            "true_label": sample["true_label"],
        },
    )
    assert p_resp.status_code == 200
    pred = p_resp.json()
    assert pred["predicted_label"] in {"BENIGN", "ATTACK"}
    assert "decision_score" in pred
    assert "anomaly_score" in pred
    assert pred["severity"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}


def test_frozen_models_loaded_and_hash_verified():
    r = client.get("/api/frozen/status")
    assert r.status_code == 200
    data = r.json()
    assert data["ready"] is True
    assert data["feature_count"] == 69
    assert set(data["thresholds"].keys()) == {
        "primary_linear_kernel_svc",
        "secondary_linear_svm",
        "independent_one_class_svm",
    }
    assert len(data["sha256_verified"]) == 3


def test_frozen_predict_matches_standalone_pipeline():
    import joblib
    import numpy as np
    from pathlib import Path
    from backend.app.services.inference import signed_log1p  # noqa: F401
    from backend.app.main import ids_service

    sample = client.get("/api/samples").json()["samples"][0]
    resp = client.post(
        "/api/frozen/predict",
        json={
            "features": sample["features"],
            "flow_id": f"parity_{sample['id']}",
            "source_split": "pytest_frozen",
            "true_label": sample["true_label"],
        },
    )
    assert resp.status_code == 200
    api_res = resp.json()

    # Independently load frozen primary and one-class pipelines and verify exact score parity
    root = Path(__file__).resolve().parents[2]
    X = ids_service.features_dict_to_frozen_array(sample["features"])

    prim = joblib.load(root / "artifacts/models/step20k_frozen/primary_linear_kernel_svc.joblib")
    expected_prim = float(prim.decision_function(X).ravel()[0])
    assert abs(api_res["decision_score"] - round(expected_prim, 6)) < 1e-6

    oc = joblib.load(root / "artifacts/models/step20k_frozen/independent_one_class_svm.joblib")
    expected_oc = -float(oc.decision_function(X).ravel()[0])
    assert abs(api_res["anomaly_score"] - round(expected_oc, 6)) < 1e-6
    assert api_res["is_anomaly"] == (expected_oc > api_res["anomaly_threshold"])


def test_ai_status_endpoint(monkeypatch):
    from backend.app.main import ai_analyst

    monkeypatch.setattr(
        ai_analyst,
        "status",
        lambda: {
            "enabled": True,
            "provider": "ollama",
            "base_url": "http://127.0.0.1:11434",
            "model": "qwen3:8b",
            "connected": True,
            "model_available": True,
            "ready": True,
            "execution_mode": "cpu",
        },
    )
    r = client.get("/api/ai/status")
    assert r.status_code == 200
    assert r.json()["ready"] is True
    assert r.json()["model"] == "qwen3:8b"


def test_ai_analyze_invalid_input_returns_422():
    r = client.post("/api/ai/analyze", json={"prediction": {"unknown_field": "x"}})
    assert r.status_code == 422


def test_ai_analyze_unavailable_returns_503(monkeypatch):
    import httpx
    from backend.app.services import ai_security_analyst

    def fail_post(*args, **kwargs):
        raise httpx.ConnectError("Ollama down")

    monkeypatch.setattr(ai_security_analyst.httpx, "post", fail_post)
    r = client.post(
        "/api/ai/analyze",
        json={"prediction": {"predicted_label": "BENIGN", "is_attack": False, "is_anomaly": True}},
    )
    assert r.status_code == 503


def test_ai_analyze_mocked_success(monkeypatch):
    from backend.app.services import ai_security_analyst

    class DummyResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"message": {"content": "1. Observed results\n2. Disagreement noted."}}

    monkeypatch.setattr(ai_security_analyst.httpx, "post", lambda *a, **kw: DummyResponse())
    r = client.post(
        "/api/ai/analyze",
        json={
            "prediction": {
                "path": "step20k_frozen",
                "model_used": "primary_linear_kernel_svc",
                "predicted_label": "BENIGN",
                "is_attack": False,
                "is_anomaly": True,
                "decision_score": -7.788,
                "threshold": -1.0183,
                "anomaly_score": 0.8378,
                "anomaly_threshold": -0.178,
                "severity": "MEDIUM",
            }
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "success"
    assert data["prediction_modified"] is False
    assert data["thresholds_modified"] is False
    assert "Observed results" in data["analysis"]
