"""FastAPI service for the exported MLflow champion model."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SERVING_DIR = Path(os.getenv("SERVING_DIR", str(PROJECT_ROOT / "serving")))
DEFAULT_FEEDBACK_DB = Path(os.getenv("FEEDBACK_DB_PATH", str(PROJECT_ROOT / "state/feedback.db")))
DEFAULT_DRIFT_SUMMARY = Path(os.getenv("DRIFT_SUMMARY_PATH", str(PROJECT_ROOT / "reports/drift/summary.json")))
DEFAULT_RUNTIME_DRIFT_SUMMARY = Path(os.getenv(
    "DRIFT_RUNTIME_SUMMARY_PATH", str(PROJECT_ROOT / "state/drift/summary.json")))


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    cpu_usage: float = Field(ge=0, le=100)
    ram_usage: float = Field(ge=0, le=100)
    disk_usage: float = Field(ge=0, le=100)
    requests_per_sec: float = Field(ge=0, le=1000)
    latency_ms: float = Field(ge=0, le=1000)
    cpu_trend: float = Field(ge=-100, le=100)


class PredictionResponse(BaseModel):
    prediction_id: UUID
    predicted_at: datetime
    saturation: Literal[0, 1]
    saturation_probability: float
    threshold: float
    model_version: int


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prediction_id: UUID
    actual_saturation: Literal[0, 1]
    observed_at: datetime | None = None

    @field_validator("observed_at")
    @classmethod
    def require_timezone(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.utcoffset() is None:
            raise ValueError("observed_at must include a timezone")
        return value


class FeedbackResponse(BaseModel):
    prediction_id: UUID
    actual_saturation: Literal[0, 1]
    predicted_saturation: Literal[0, 1]
    correct: bool
    recorded: bool


class ModelRuntime:
    def __init__(self, model, threshold: float, manifest: dict):
        self.model = model
        self.threshold = threshold
        self.manifest = manifest
        self.features = manifest["features"]

    @classmethod
    def load(cls, directory: Path) -> "ModelRuntime":
        model_path = directory / "model.joblib"
        manifest_path = directory / "model_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if actual_hash != manifest["model_sha256"]:
            raise ValueError("Serving model checksum does not match the manifest")
        bundle = joblib.load(model_path)
        if bundle["features"] != manifest["features"]:
            raise ValueError("Serving model features do not match the manifest")
        if float(bundle["threshold"]) != float(manifest["threshold"]):
            raise ValueError("Serving model threshold does not match the manifest")
        return cls(bundle["model"], float(bundle["threshold"]), manifest)


class PredictionStore:
    """Small local SQLite store for prediction IDs and their eventual outcomes."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id TEXT PRIMARY KEY,
                    predicted_at TEXT NOT NULL,
                    model_version INTEGER NOT NULL,
                    saturation INTEGER NOT NULL,
                    probability REAL NOT NULL,
                    features_json TEXT NOT NULL
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS feedback (
                    prediction_id TEXT PRIMARY KEY REFERENCES predictions(prediction_id),
                    actual_saturation INTEGER NOT NULL,
                    observed_at TEXT,
                    recorded_at TEXT NOT NULL
                )
            """)

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30)

    def ping(self) -> None:
        with self.connect() as connection:
            connection.execute("SELECT 1").fetchone()

    def save_prediction(self, prediction_id: str, predicted_at: str, version: int,
                        saturation: int, probability: float, features: dict) -> None:
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?)",
                (prediction_id, predicted_at, version, saturation, probability,
                 json.dumps(features, sort_keys=True)),
            )

    def save_feedback(self, prediction_id: str, actual: int,
                      observed_at: str | None) -> int:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT saturation FROM predictions WHERE prediction_id = ?",
                (prediction_id,),
            ).fetchone()
            if row is None:
                raise KeyError(prediction_id)
            try:
                connection.execute(
                    "INSERT INTO feedback VALUES (?, ?, ?, ?)",
                    (prediction_id, actual, observed_at,
                     datetime.now(timezone.utc).isoformat()),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("Feedback already recorded") from exc
            return int(row[0])


def create_app(serving_dir: Path = DEFAULT_SERVING_DIR,
               feedback_db: Path = DEFAULT_FEEDBACK_DB,
               drift_summary: Path = DEFAULT_DRIFT_SUMMARY,
               runtime_drift_summary: Path = DEFAULT_RUNTIME_DRIFT_SUMMARY) -> FastAPI:
    """Create an isolated app so tests can use temporary SQLite files."""
    serving_dir = Path(serving_dir)
    feedback_db = Path(feedback_db)
    drift_summary = Path(drift_summary)
    runtime_drift_summary = Path(runtime_drift_summary)
    registry = CollectorRegistry()
    predictions = Counter(
        "saturation_predictions_total", "Predictions by predicted class", ["prediction"],
        registry=registry,
    )
    feedback = Counter(
        "saturation_feedback_total", "Recorded feedback by correctness", ["correct"],
        registry=registry,
    )
    duration = Histogram(
        "saturation_prediction_duration_seconds", "Prediction request duration",
        registry=registry,
    )
    model_info = Gauge(
        "saturation_model_info", "Loaded model version", ["name", "version", "alias"],
        registry=registry,
    )
    drift_share = Gauge(
        "saturation_data_drift_share", "Share of model features with detected drift",
        ["source"], registry=registry,
    )
    drift_detected = Gauge(
        "saturation_data_drift_detected", "Dataset-level drift flag from Evidently",
        ["source"], registry=registry,
    )
    drift_report_valid = Gauge(
        "saturation_drift_report_valid", "Latest drift summary is readable", registry=registry,
    )
    for predicted_class in ("0", "1"):
        predictions.labels(predicted_class).inc(0)
    for correct in ("false", "true"):
        feedback.labels(correct).inc(0)

    def refresh_drift_metrics() -> None:
        drift_share.clear()
        drift_detected.clear()
        try:
            summary = json.loads(drift_summary.read_text(encoding="utf-8"))
            batches = dict(summary["batches"])
            if runtime_drift_summary.is_file():
                runtime = json.loads(runtime_drift_summary.read_text(encoding="utf-8"))
                if runtime["reference_sha256"] != summary["reference_sha256"]:
                    raise ValueError("Runtime drift report uses a different reference dataset")
                batches.update(runtime["batches"])
            for source, batch in batches.items():
                drift_share.labels(source).set(float(batch["drift_share"]))
                drift_detected.labels(source).set(int(batch["drift_detected"]))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            drift_report_valid.set(0)
        else:
            drift_report_valid.set(1)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = ModelRuntime.load(serving_dir)
        app.state.store = PredictionStore(feedback_db)
        manifest = app.state.runtime.manifest
        model_info.labels(manifest["registered_model"], str(manifest["version"]),
                          manifest["alias_at_export"]).set(1)
        yield

    app = FastAPI(title="Server CPU Saturation API", version="1.0.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        try:
            app.state.store.ping()
        except sqlite3.Error as exc:
            raise HTTPException(status_code=503, detail="Feedback database unavailable") from exc
        return {"status": "ok", "model_version": app.state.runtime.manifest["version"]}

    @app.get("/model-info")
    def get_model_info():
        return app.state.runtime.manifest

    @app.get("/metrics")
    def get_metrics():
        refresh_drift_metrics()
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/predict", response_model=PredictionResponse)
    def predict(request: PredictionRequest):
        started = time.perf_counter()
        runtime = app.state.runtime
        features = request.model_dump()
        frame = pd.DataFrame([features], columns=runtime.features)
        probability = float(runtime.model.predict_proba(frame)[:, 1][0])
        saturation = int(probability >= runtime.threshold)
        prediction_id = uuid4()
        predicted_at = datetime.now(timezone.utc)
        app.state.store.save_prediction(
            str(prediction_id), predicted_at.isoformat(), runtime.manifest["version"],
            saturation, probability, features,
        )
        predictions.labels(str(saturation)).inc()
        duration.observe(time.perf_counter() - started)
        return PredictionResponse(
            prediction_id=prediction_id, predicted_at=predicted_at,
            saturation=saturation, saturation_probability=probability,
            threshold=runtime.threshold, model_version=runtime.manifest["version"],
        )

    @app.post("/feedback", response_model=FeedbackResponse)
    def record_feedback(request: FeedbackRequest):
        try:
            predicted = app.state.store.save_feedback(
                str(request.prediction_id), request.actual_saturation,
                request.observed_at.isoformat() if request.observed_at else None,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Unknown prediction_id") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        correct = predicted == request.actual_saturation
        feedback.labels(str(correct).lower()).inc()
        return FeedbackResponse(
            prediction_id=request.prediction_id,
            actual_saturation=request.actual_saturation,
            predicted_saturation=predicted,
            correct=correct, recorded=True,
        )

    return app


app = create_app()
