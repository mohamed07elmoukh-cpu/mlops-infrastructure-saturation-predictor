"""The release gate must accept the baseline and reject degraded outcomes."""

import copy
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.quality_gate import evaluate_gate  # noqa: E402
from src.export_candidate_model import export_candidate  # noqa: E402


def inputs():
    experiment = json.loads((ROOT / "reports/model_experiment.json").read_text(encoding="utf-8"))
    quality = json.loads((ROOT / "reports/data_quality.json").read_text(encoding="utf-8"))
    thresholds = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))["quality_gate"]
    return experiment, quality, thresholds


def test_gate_accepts_current_experiment_and_rejects_low_recall():
    experiment, quality, thresholds = inputs()
    assert evaluate_gate(experiment, quality, thresholds)["passed"] is True
    degraded = copy.deepcopy(experiment)
    degraded["test"]["recall"] = 0.1
    result = evaluate_gate(degraded, quality, thresholds)
    assert result["passed"] is False
    assert result["checks"]["test_recall"]["passed"] is False


def test_gate_rejects_missing_positive_test_class():
    experiment, quality, thresholds = inputs()
    invalid_quality = copy.deepcopy(quality)
    invalid_quality["datasets"]["test"]["class_counts"]["1"] = 0
    assert evaluate_gate(experiment, invalid_quality, thresholds)["passed"] is False


def test_candidate_export_preserves_run_and_model_hash(tmp_path):
    experiment, _, _ = inputs()
    manifest = export_candidate(ROOT, tmp_path / "serving")
    assert manifest["alias_at_export"] == "candidate"
    assert manifest["version"] == 0
    assert manifest["run_id"] == experiment["selected_run_id"]
    assert len(manifest["model_sha256"]) == 64
