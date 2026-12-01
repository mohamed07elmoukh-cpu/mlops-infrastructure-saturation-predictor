"""Drift report integrity and production-observation extraction."""

import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.generate_dataset import generate_all_datasets, load_config  # noqa: E402
from src.monitor_drift import FEATURES, extract_summary, feature_digest, run_drift, source_frame  # noqa: E402
from src.split_dataset import chronological_split, load_split_config  # noqa: E402


def test_saved_evidently_reports_match_concise_summary():
    summary = json.loads((ROOT / "reports/drift/summary.json").read_text(encoding="utf-8"))
    for source in ("stable", "drift"):
        snapshot = json.loads((ROOT / f"reports/drift/{source}.json").read_text(encoding="utf-8"))
        extracted = extract_summary(snapshot, 0.5)
        recorded = summary["batches"][source]
        assert extracted["drifted_features"] == recorded["drifted_features"]
        assert extracted["drift_share"] == pytest.approx(recorded["drift_share"])
        assert extracted["drift_detected"] == recorded["drift_detected"]
        assert (ROOT / f"reports/drift/{source}.html").is_file()
    assert summary["batches"]["stable"]["drift_detected"] is False
    assert summary["batches"]["drift"]["drift_detected"] is True


def test_reference_digest_is_stable_when_data_are_regenerated():
    params = ROOT / "params.yaml"
    simulation = load_config(params)
    generated = generate_all_datasets(simulation)["main"]
    regenerated = chronological_split(generated, simulation, load_split_config(params))["train"]
    stored = pd.read_csv(ROOT / "data/processed/train.csv")
    assert feature_digest(regenerated) == feature_digest(stored)


def test_production_reader_uses_only_current_model_features(tmp_path):
    database = tmp_path / "feedback.db"
    frame = pd.read_csv(ROOT / "data/monitoring/stable_metrics.csv").head(60)
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE predictions (predicted_at TEXT, features_json TEXT)")
        connection.executemany(
            "INSERT INTO predictions VALUES (?, ?)",
            [(str(row.timestamp), json.dumps({name: float(getattr(row, name)) for name in FEATURES}))
             for row in frame.itertuples(index=False)],
        )
    features, digest, latest = source_frame("api", ROOT, database, max_rows=50)
    assert len(features) == 50
    assert features.columns.tolist() == FEATURES
    assert len(digest) == 64
    assert latest == str(frame.timestamp.iloc[-1])
    result = run_drift("api", ROOT, database, tmp_path / "reports")
    assert result["rows"] == 60
    assert (tmp_path / "reports/api.html").is_file()
    assert (tmp_path / "reports/api.json").is_file()


def test_production_report_requires_meaningful_sample(tmp_path):
    database = tmp_path / "feedback.db"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE predictions (predicted_at TEXT, features_json TEXT)")
        connection.execute("INSERT INTO predictions VALUES (?, ?)",
                           ("2025-01-06 12:00:00", json.dumps({name: 50.0 for name in FEATURES})))
    with pytest.raises(ValueError, match="need at least"):
        run_drift("api", ROOT, database, tmp_path / "reports")
