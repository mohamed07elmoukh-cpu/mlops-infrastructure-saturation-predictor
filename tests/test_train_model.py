"""Checks for model evaluation, lineage and feature leakage."""

import sys
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train_model import (  # noqa: E402
    FEATURES, candidate_models, choose_threshold, classification_metrics,
    read_verified_data,
)


def test_model_inputs_exclude_timestamp_and_target():
    assert "timestamp" not in FEATURES
    assert "saturation" not in FEATURES
    assert len(FEATURES) == 6
    assert set(candidate_models(42)) == {"Logistic Regression", "Random Forest"}


def test_threshold_and_confusion_counts():
    labels = pd.Series([0, 0, 1, 1])
    scores = np.array([0.05, 0.4, 0.6, 0.9])
    threshold = choose_threshold(labels, scores)
    metrics = classification_metrics(labels, scores, threshold)
    assert threshold == 0.6
    assert metrics["f1"] == 1.0
    assert (metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]) == (2, 0, 0, 2)


def test_training_inputs_have_verified_dataset_versions():
    frames, versions, _ = read_verified_data(ROOT, ROOT / "params.yaml")
    assert set(frames) == {"train", "validation", "test"}
    for role, frame in frames.items():
        assert len(frame) == versions[role]["rows"]
        assert len(versions[role]["sha256"]) == 64
        assert len(versions[role]["dvc_md5"]) == 32


def test_saved_model_reproduces_reported_test_metrics():
    with (ROOT / "reports/model_experiment.json").open(encoding="utf-8") as handle:
        report = json.load(handle)
    bundle = joblib.load(ROOT / report["model_path"])
    assert bundle["features"] == report["features"] == FEATURES
    assert bundle["dataset_versions"] == report["dataset_versions"]
    assert bundle["git_commit"] == report["git_commit"]
    test = pd.read_csv(ROOT / "data/processed/test.csv")
    scores = bundle["model"].predict_proba(test[FEATURES])[:, 1]
    actual = classification_metrics(test["saturation"], scores, bundle["threshold"])
    for metric, value in report["test"].items():
        assert actual[metric] == pytest.approx(value)
    assert report["selected_model"] in report["candidates"]
    assert len(report["candidates"]) == 2
