"""Package the newly trained CI winner as an unregistered candidate image input."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import joblib

if __package__:
    from .generate_dataset import PROJECT_ROOT
    from .register_model import REGISTERED_NAME
    from .train_model import FEATURES
else:
    from generate_dataset import PROJECT_ROOT
    from register_model import REGISTERED_NAME
    from train_model import FEATURES


def export_candidate(root: Path = PROJECT_ROOT, destination: Path | None = None) -> dict:
    destination = destination or root / "serving"
    with (root / "reports/model_experiment.json").open(encoding="utf-8") as handle:
        report = json.load(handle)
    source = root / "models/selected_model.joblib"
    bundle = joblib.load(source)
    selected = report["selected_model"]
    threshold = float(report["candidates"][selected]["threshold"])
    if (bundle["features"] != FEATURES or bundle["threshold"] != threshold
            or bundle["dataset_versions"] != report["dataset_versions"]
            or bundle["git_commit"] != report["git_commit"]):
        raise ValueError("Candidate model differs from the experiment report")
    destination.mkdir(parents=True, exist_ok=True)
    model_path = destination / "model.joblib"
    shutil.copyfile(source, model_path)
    manifest = {
        "registered_model": REGISTERED_NAME,
        "alias_at_export": "candidate",
        "version": 0,
        "run_id": report["selected_run_id"],
        "model_type": selected,
        "training_git_commit": report["git_commit"],
        "features": FEATURES,
        "threshold": threshold,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "dataset_versions": report["dataset_versions"],
    }
    (destination / "model_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    result = export_candidate()
    print(f"Packaged candidate from MLflow run {result['run_id']}")
