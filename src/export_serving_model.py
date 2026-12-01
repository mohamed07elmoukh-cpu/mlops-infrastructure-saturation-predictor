"""Export the current MLflow champion into a portable API deployment bundle."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import joblib
import mlflow

if __package__:
    from .generate_dataset import PROJECT_ROOT
    from .register_model import REGISTERED_NAME, client_for
    from .train_model import FEATURES, read_verified_data, tracking_uri
else:
    from generate_dataset import PROJECT_ROOT
    from register_model import REGISTERED_NAME, client_for
    from train_model import FEATURES, read_verified_data, tracking_uri


def export_champion(root: Path = PROJECT_ROOT) -> dict:
    """Copy the version behind `champion` with exact metadata and a checksum."""
    _, dataset_versions, _ = read_verified_data(root, root / "params.yaml")
    client = client_for(root)
    version = client.get_model_version_by_alias(REGISTERED_NAME, "champion")
    source = mlflow.artifacts.download_artifacts(
        run_id=version.run_id,
        artifact_path="model/candidate_model.joblib",
        tracking_uri=tracking_uri(root),
    )
    bundle = joblib.load(source)
    if bundle["features"] != FEATURES:
        raise ValueError("Champion feature order does not match the API contract")
    threshold = float(bundle["threshold"])
    if threshold != float(version.tags["decision_threshold"]):
        raise ValueError("Champion threshold differs from its registry version")

    destination = root / "serving"
    destination.mkdir(parents=True, exist_ok=True)
    model_path = destination / "model.joblib"
    shutil.copyfile(source, model_path)
    manifest = {
        "registered_model": REGISTERED_NAME,
        "alias_at_export": "champion",
        "version": int(version.version),
        "run_id": version.run_id,
        "model_type": version.tags["model_type"],
        "training_git_commit": version.tags["training_git_commit"],
        "features": FEATURES,
        "threshold": threshold,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "dataset_versions": dataset_versions,
    }
    (destination / "model_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    result = export_champion()
    print(f"Exported {result['registered_model']}@champion v{result['version']} "
          f"from run {result['run_id']}")
