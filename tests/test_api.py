"""HTTP contracts, model provenance, metrics and durable feedback."""

import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.api import create_app  # noqa: E402


SERVING = ROOT / "serving"
PAYLOAD = {
    "cpu_usage": 78.0,
    "ram_usage": 55.0,
    "disk_usage": 47.0,
    "requests_per_sec": 160.0,
    "latency_ms": 75.0,
    "cpu_trend": 12.0,
}


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(SERVING, tmp_path / "feedback.db")) as active:
        yield active


def test_exported_model_has_valid_manifest_and_matches_registry_snapshot():
    manifest = json.loads((SERVING / "model_manifest.json").read_text(encoding="utf-8"))
    model_path = SERVING / "model.joblib"
    assert manifest["model_sha256"] == hashlib.sha256(model_path.read_bytes()).hexdigest()
    bundle = joblib.load(model_path)
    assert bundle["threshold"] == manifest["threshold"]
    assert bundle["features"] == manifest["features"]
    registry = json.loads((ROOT / "reports/model_registry.json").read_text(encoding="utf-8"))
    assert manifest["version"] == registry["aliases"]["champion"]


def test_health_model_info_and_prediction(client):
    health = client.get("/health")
    info = client.get("/model-info")
    assert health.status_code == info.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["model_version"] == info.json()["version"]
    assert info.json()["alias_at_export"] == "champion"

    response = client.post("/predict", json=PAYLOAD)
    assert response.status_code == 200
    result = response.json()
    bundle = joblib.load(SERVING / "model.joblib")
    expected_probability = bundle["model"].predict_proba(
        pd.DataFrame([PAYLOAD], columns=bundle["features"])
    )[0, 1]
    assert result["saturation_probability"] == pytest.approx(expected_probability)
    assert result["saturation"] == int(expected_probability >= bundle["threshold"])
    assert result["model_version"] == info.json()["version"]
    assert result["prediction_id"]
    assert result["predicted_at"].endswith("Z")
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "saturation_predictions_total" in metrics.text
    assert "saturation_prediction_duration_seconds" in metrics.text
    assert "saturation_model_info" in metrics.text


@pytest.mark.parametrize("change", [
    {"cpu_usage": 101},
    {"ram_usage": -1},
    {"requests_per_sec": 1001},
    {"cpu_trend": 101},
    {"cpu_usage": "NaN"},
    {"extra": 1},
])
def test_predict_rejects_invalid_payloads(client, change):
    assert client.post("/predict", json={**PAYLOAD, **change}).status_code == 422


def test_predict_requires_every_feature(client):
    incomplete = {key: value for key, value in PAYLOAD.items() if key != "latency_ms"}
    assert client.post("/predict", json=incomplete).status_code == 422


def test_feedback_is_linked_to_prediction_and_persisted(tmp_path):
    database = tmp_path / "feedback.db"
    with TestClient(create_app(SERVING, database)) as first:
        predicted = first.post("/predict", json=PAYLOAD).json()
        payload = {
            "prediction_id": predicted["prediction_id"],
            "actual_saturation": predicted["saturation"],
            "observed_at": "2025-01-06T12:15:00Z",
        }
        feedback = first.post("/feedback", json=payload)
        assert feedback.status_code == 200
        assert feedback.json()["correct"] is True
        assert first.post("/feedback", json=payload).status_code == 409
        assert first.post("/feedback", json={**payload, "prediction_id": str(uuid4())}).status_code == 404
        assert first.post("/feedback", json={**payload, "observed_at": "2025-01-06T12:15:00"}).status_code == 422
        assert "saturation_feedback_total" in first.get("/metrics").text
    with TestClient(create_app(SERVING, database)) as second:
        assert second.get("/health").status_code == 200
        with sqlite3.connect(database) as connection:
            assert connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 1
            assert connection.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 1


def test_corrupt_model_is_rejected_at_startup(tmp_path):
    bad_serving = tmp_path / "serving"
    bad_serving.mkdir()
    (bad_serving / "model.joblib").write_bytes(b"corrupt")
    (bad_serving / "model_manifest.json").write_bytes(
        (SERVING / "model_manifest.json").read_bytes()
    )
    with pytest.raises(ValueError, match="checksum"):
        with TestClient(create_app(bad_serving, tmp_path / "feedback.db")):
            pass


def test_metrics_include_evidently_summary(tmp_path):
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"batches": {
        "stable": {"drift_share": 0.1667, "drift_detected": False},
        "drift": {"drift_share": 0.8333, "drift_detected": True},
    }}), encoding="utf-8")
    with TestClient(create_app(SERVING, tmp_path / "feedback.db", summary,
                               tmp_path / "runtime.json")) as client:
        metrics = client.get("/metrics").text
        assert 'saturation_data_drift_share{source="stable"} 0.1667' in metrics
        assert 'saturation_data_drift_detected{source="drift"} 1.0' in metrics
        assert "saturation_drift_report_valid 1.0" in metrics
        summary.write_text("invalid", encoding="utf-8")
        invalid_metrics = client.get("/metrics").text
        assert "saturation_drift_report_valid 0.0" in invalid_metrics
        assert 'saturation_data_drift_share{source="stable"}' not in invalid_metrics


def test_metrics_merge_runtime_drift_without_changing_reference(tmp_path):
    reference = tmp_path / "reference.json"
    runtime = tmp_path / "runtime.json"
    reference.write_text(json.dumps({
        "reference_sha256": "abc", "batches": {
            "stable": {"drift_share": 0.1667, "drift_detected": False},
        },
    }), encoding="utf-8")
    runtime.write_text(json.dumps({
        "reference_sha256": "abc", "batches": {
            "api": {"drift_share": 0.5, "drift_detected": True},
        },
    }), encoding="utf-8")
    with TestClient(create_app(SERVING, tmp_path / "feedback.db", reference, runtime)) as client:
        metrics = client.get("/metrics").text
        assert 'saturation_data_drift_share{source="stable"} 0.1667' in metrics
        assert 'saturation_data_drift_share{source="api"} 0.5' in metrics
        runtime.write_text(json.dumps({"reference_sha256": "different", "batches": {}}),
                           encoding="utf-8")
        invalid_metrics = client.get("/metrics").text
        assert "saturation_drift_report_valid 0.0" in invalid_metrics
        assert 'saturation_data_drift_share{source="api"}' not in invalid_metrics
