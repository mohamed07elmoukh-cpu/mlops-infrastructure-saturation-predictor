"""Apply fixed release criteria after data validation and model evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

if __package__:
    from .generate_dataset import PROJECT_ROOT
else:
    from generate_dataset import PROJECT_ROOT


def evaluate_gate(experiment: dict, quality: dict, thresholds: dict) -> dict:
    selected = experiment["selected_model"]
    validation = experiment["candidates"][selected]["validation"]
    test = experiment["test"]
    test_class_counts = quality["datasets"]["test"]["class_counts"]
    values = {
        "validation_average_precision": validation["average_precision"],
        "test_average_precision": test["average_precision"],
        "test_recall": test["recall"],
        "test_f1": test["f1"],
        "test_positive_examples": test_class_counts["1"],
    }
    checks = {}
    for metric, value in values.items():
        minimum = thresholds[f"min_{metric}"]
        checks[metric] = {"value": value, "minimum": minimum, "passed": value >= minimum}
    return {"passed": all(item["passed"] for item in checks.values()),
            "selected_model": selected, "checks": checks}


def main() -> None:
    root = PROJECT_ROOT
    with (root / "params.yaml").open(encoding="utf-8") as handle:
        thresholds = yaml.safe_load(handle)["quality_gate"]
    with (root / "reports/model_experiment.json").open(encoding="utf-8") as handle:
        experiment = json.load(handle)
    with (root / "reports/data_quality.json").open(encoding="utf-8") as handle:
        quality = json.load(handle)
    result = evaluate_gate(experiment, quality, thresholds)
    path = root / "reports/quality_gate.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, check in result["checks"].items():
        print(f"{name}: {check['value']:.4f} >= {check['minimum']:.4f}: "
              f"{'PASS' if check['passed'] else 'FAIL'}")
    if not result["passed"]:
        raise SystemExit("Quality gate rejected this candidate")
    print("Quality gate accepted this candidate")


if __name__ == "__main__":
    main()
