"""Register existing MLflow runs and manage candidate/champion aliases locally."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import joblib
import mlflow
import mlflow.pyfunc
import pandas as pd
from mlflow.tracking import MlflowClient

if __package__:
    from .generate_dataset import PROJECT_ROOT
    from .train_model import EXPERIMENT_NAME, FEATURES, read_verified_data, tracking_uri
else:
    from generate_dataset import PROJECT_ROOT
    from train_model import EXPERIMENT_NAME, FEATURES, read_verified_data, tracking_uri


REGISTERED_NAME = "server_cpu_saturation_15min"
REPORT_PATH = Path("reports/model_registry.json")


class SaturationModel(mlflow.pyfunc.PythonModel):
    """Keep the validation-selected threshold with the estimator."""

    def __init__(self, estimator, threshold: float, features: list[str]):
        self.estimator = estimator
        self.threshold = threshold
        self.features = features

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        missing = set(self.features) - set(model_input.columns)
        if missing:
            raise ValueError(f"Missing model features: {sorted(missing)}")
        probabilities = self.estimator.predict_proba(model_input[self.features])[:, 1]
        return pd.DataFrame({
            "saturation_probability": probabilities,
            "saturation": (probabilities >= self.threshold).astype(int),
        })


def client_for(root: Path) -> MlflowClient:
    uri = tracking_uri(root)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def load_experiment_report(root: Path) -> dict:
    path = root / "reports/model_experiment.json"
    with path.open(encoding="utf-8") as handle:
        report = json.load(handle)
    _, versions, _ = read_verified_data(root, root / "params.yaml")
    if report["dataset_versions"] != versions or report["features"] != FEATURES:
        raise ValueError("Experiment report does not match the current dataset versions")
    if len(report["candidates"]) != 2:
        raise ValueError("Expected exactly two trained candidate algorithms")
    return report


def previous_champion_run(client: MlflowClient, current_run_id: str) -> str | None:
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise ValueError("Training experiment does not exist")
    runs = client.search_runs([experiment.experiment_id], max_results=1000,
                              order_by=["attributes.start_time DESC"])
    previous = [run for run in runs if run.info.run_id != current_run_id
                and run.info.status == "FINISHED"
                and run.data.tags.get("selected_model") == "true"]
    return previous[0].info.run_id if previous else None


def version_for_run(client: MlflowClient, run_id: str):
    versions = client.search_model_versions(f"name = '{REGISTERED_NAME}'")
    matches = [version for version in versions if version.run_id == run_id]
    return min(matches, key=lambda version: int(version.version)) if matches else None


def register_existing_run(client: MlflowClient, root: Path, run_id: str,
                          model_type: str, training_features: pd.DataFrame):
    """Reuse an existing version or log a pyfunc model into its original run."""
    existing = version_for_run(client, run_id)
    if existing is not None:
        return existing

    run = client.get_run(run_id)
    if run.info.status != "FINISHED":
        raise ValueError(f"Run {run_id} is not finished")
    bundle_path = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="model/candidate_model.joblib",
        tracking_uri=tracking_uri(root),
    )
    bundle = joblib.load(bundle_path)
    if bundle["features"] != FEATURES:
        raise ValueError(f"Feature order differs for run {run_id}")
    threshold = float(bundle["threshold"])
    wrapped = SaturationModel(bundle["model"], threshold, FEATURES)
    with mlflow.start_run(run_id=run_id):
        mlflow.pyfunc.log_model(
            name="registered_predictor",
            python_model=wrapped,
            registered_model_name=REGISTERED_NAME,
            input_example=training_features.head(3),
            await_registration_for=30,
            metadata={"decision_threshold": threshold, "training_run_id": run_id},
        )
    version = version_for_run(client, run_id)
    if version is None:
        raise RuntimeError(f"Model version was not created for run {run_id}")
    lineage = run.data.tags
    tags = {
        "model_type": model_type,
        "training_run_id": run_id,
        "training_git_commit": lineage.get("git_commit", "unknown"),
        "registration_git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "decision_threshold": str(threshold),
        "train_dvc_md5": lineage.get("dataset_train_dvc_md5", "unknown"),
        "validation_dvc_md5": lineage.get("dataset_validation_dvc_md5", "unknown"),
        "test_dvc_md5": lineage.get("dataset_test_dvc_md5", "unknown"),
    }
    for key, value in tags.items():
        client.set_model_version_tag(REGISTERED_NAME, version.version, key, value)
    return client.get_model_version(REGISTERED_NAME, version.version)


def snapshot(client: MlflowClient, root: Path) -> dict:
    versions = sorted(client.search_model_versions(f"name = '{REGISTERED_NAME}'"),
                      key=lambda item: int(item.version))
    if not versions:
        raise ValueError("No versions registered")
    aliases = {}
    for alias in ("candidate", "champion"):
        try:
            aliases[alias] = int(client.get_model_version_by_alias(REGISTERED_NAME, alias).version)
        except mlflow.exceptions.MlflowException:
            aliases[alias] = None
    result = {
        "registered_model": REGISTERED_NAME,
        "tracking_store": "mlflow.db",
        "artifact_store": "mlartifacts/",
        "aliases": aliases,
        "versions": [
            {"version": int(item.version), "run_id": item.run_id,
             "model_type": item.tags.get("model_type"),
             "threshold": float(item.tags["decision_threshold"])
             if "decision_threshold" in item.tags else None,
             "training_git_commit": item.tags.get("training_git_commit"),
             "train_dvc_md5": item.tags.get("train_dvc_md5")}
            for item in versions
        ],
    }
    path = root / REPORT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def bootstrap(root: Path = PROJECT_ROOT) -> dict:
    """Register an archived predecessor, the selected champion, and an alternative candidate."""
    report = load_experiment_report(root)
    client = client_for(root)
    train = pd.read_csv(root / "data/processed/train.csv")
    features = train[FEATURES]
    champion_name = report["selected_model"]
    champion_run = report["selected_run_id"]
    candidate_name = next(name for name in report["candidates"] if name != champion_name)
    candidate_run = report["candidates"][candidate_name]["run_id"]

    old_run = previous_champion_run(client, champion_run)
    if old_run is not None:
        register_existing_run(client, root, old_run, champion_name, features)
    champion = register_existing_run(client, root, champion_run, champion_name, features)
    candidate = register_existing_run(client, root, candidate_run, candidate_name, features)
    client.update_registered_model(
        REGISTERED_NAME,
        description="15-minute CPU saturation classifier; aliases are registry pointers, not deployments.",
    )
    client.set_registered_model_alias(REGISTERED_NAME, "champion", champion.version)
    client.set_registered_model_alias(REGISTERED_NAME, "candidate", candidate.version)
    return snapshot(client, root)


def rollback(version: int, root: Path = PROJECT_ROOT) -> dict:
    """Move champion to any retained version; do not delete or overwrite versions."""
    client = client_for(root)
    client.get_model_version(REGISTERED_NAME, str(version))
    client.set_registered_model_alias(REGISTERED_NAME, "champion", str(version))
    return snapshot(client, root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("bootstrap", help="Register versions and assign aliases")
    subparsers.add_parser("show", help="Show versions and aliases")
    rollback_parser = subparsers.add_parser("rollback", help="Move champion to an older version")
    rollback_parser.add_argument("--version", type=int, required=True)
    args = parser.parse_args()
    if args.command == "bootstrap":
        result = bootstrap()
    elif args.command == "rollback":
        result = rollback(args.version)
    else:
        result = snapshot(client_for(PROJECT_ROOT), PROJECT_ROOT)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
