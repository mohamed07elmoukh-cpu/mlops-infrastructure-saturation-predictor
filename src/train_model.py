"""Compare two classifiers, track both in local MLflow, and test the winner once."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import joblib
import mlflow
import mlflow.data
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

if __package__:
    from .generate_dataset import METRIC_COLUMNS, PROJECT_ROOT, load_config
    from .validate_data import DATASETS, make_report, sha256
else:
    from generate_dataset import METRIC_COLUMNS, PROJECT_ROOT, load_config
    from validate_data import DATASETS, make_report, sha256


FEATURES = METRIC_COLUMNS + ["cpu_trend"]
EXPERIMENT_NAME = "server_cpu_saturation_15min"


def tracking_uri(root: Path) -> str:
    """Use a local SQLite store supported by current MLflow releases."""
    return "sqlite:///" + (root / "mlflow.db").resolve().as_posix()


def read_verified_data(root: Path, config_path: Path) -> tuple[dict, dict, dict]:
    """Fail if CSVs, quality manifest, or DVC pointers are stale."""
    report_path = root / "reports/data_quality.json"
    with report_path.open(encoding="utf-8") as handle:
        saved_report = json.load(handle)
    current_report = make_report(root, config_path)
    if saved_report != current_report:
        raise ValueError("Quality manifest is stale; rerun src/validate_data.py")

    versions = {}
    for role in ("train", "validation", "test"):
        relative_path = DATASETS[role]
        pointer_path = root / f"{relative_path}.dvc"
        import yaml
        with pointer_path.open(encoding="utf-8") as handle:
            pointer = yaml.safe_load(handle)
        dvc_md5 = pointer["outs"][0]["md5"]
        import hashlib
        actual_md5 = hashlib.md5((root / relative_path).read_bytes()).hexdigest()
        if dvc_md5 != actual_md5:
            raise ValueError(f"DVC version is stale for {relative_path}; run dvc add")
        versions[role] = {
            "path": relative_path,
            "sha256": current_report["datasets"][role]["sha256"],
            "dvc_md5": dvc_md5,
            "rows": current_report["datasets"][role]["rows"],
        }
    frames = {role: pd.read_csv(root / DATASETS[role], parse_dates=["timestamp"])
              for role in versions}
    return frames, versions, current_report


def choose_threshold(y_true: pd.Series, scores: np.ndarray) -> float:
    """Maximize validation F1; ties prefer a higher, more selective threshold."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], 1e-12
    )
    winners = np.flatnonzero(np.isclose(f1, f1.max()))
    return float(thresholds[winners[-1]])


def classification_metrics(y_true: pd.Series, scores: np.ndarray, threshold: float) -> dict:
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def candidate_models(seed: int) -> dict:
    """Two fixed candidates; no hyperparameter search touches validation/test."""
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000,
                               random_state=seed),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=5,
            class_weight="balanced_subsample", random_state=seed, n_jobs=-1,
        ),
    }


def git_revision(root: Path) -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()


def run_experiment(root: Path = PROJECT_ROOT, config_path: Path | None = None) -> dict:
    config_path = config_path or root / "params.yaml"
    simulation = load_config(config_path)
    frames, versions, quality_report = read_verified_data(root, config_path)
    data = {role: (frame[FEATURES], frame["saturation"])
            for role, frame in frames.items()}
    revision = git_revision(root)

    mlflow.set_tracking_uri(tracking_uri(root))
    client = MlflowClient()
    if client.get_experiment_by_name(EXPERIMENT_NAME) is None:
        client.create_experiment(
            EXPERIMENT_NAME, artifact_location=(root / "mlartifacts").as_uri()
        )
    mlflow.set_experiment(EXPERIMENT_NAME)
    results = {}
    trained = {}
    for name, model in candidate_models(simulation["seed"]).items():
        with mlflow.start_run(run_name=name) as run:
            mlflow.set_tags({
                "git_commit": revision,
                "configuration_sha256": quality_report["configuration_sha256"],
                "quality_report_sha256": sha256(root / "reports/data_quality.json"),
                "selection_metric": "validation_average_precision",
                "dataset_train_dvc_md5": versions["train"]["dvc_md5"],
                "dataset_validation_dvc_md5": versions["validation"]["dvc_md5"],
                "dataset_test_dvc_md5": versions["test"]["dvc_md5"],
                "dataset_train_sha256": versions["train"]["sha256"],
                "dataset_validation_sha256": versions["validation"]["sha256"],
                "dataset_test_sha256": versions["test"]["sha256"],
            })
            mlflow.log_params({
                "model_type": name,
                "random_state": simulation["seed"],
                "features": ",".join(FEATURES),
                "positive_class": 1,
                "training_rows": len(frames["train"]),
                "validation_rows": len(frames["validation"]),
            })
            if name == "Logistic Regression":
                mlflow.log_params({"C": 1.0, "class_weight": "balanced", "max_iter": 2000})
            else:
                mlflow.log_params({"n_estimators": 200, "max_depth": 8,
                                   "min_samples_leaf": 5, "class_weight": "balanced_subsample"})
            for role in ("train", "validation"):
                mlflow.log_input(
                    mlflow.data.from_pandas(
                        frames[role], source=(root / DATASETS[role]).as_uri(),
                        name=role, digest=versions[role]["dvc_md5"],
                    ),
                    context="training" if role == "train" else "validation",
                )
            mlflow.log_dict(versions, "lineage/dataset_versions.json")
            mlflow.log_artifact(str(config_path), artifact_path="lineage")
            mlflow.log_artifact(str(root / "reports/data_quality.json"), artifact_path="lineage")

            model.fit(*data["train"])
            validation_scores = model.predict_proba(data["validation"][0])[:, 1]
            threshold = choose_threshold(data["validation"][1], validation_scores)
            metrics = classification_metrics(data["validation"][1], validation_scores, threshold)
            mlflow.log_param("decision_threshold", threshold)
            mlflow.log_metrics({f"validation_{key}": value for key, value in metrics.items()})
            mlflow.log_dict({"threshold": threshold, "metrics": metrics},
                            "evaluation/validation.json")
            with tempfile.TemporaryDirectory() as temporary:
                candidate_path = Path(temporary) / "candidate_model.joblib"
                joblib.dump({"model": model, "threshold": threshold, "features": FEATURES},
                            candidate_path)
                mlflow.log_artifact(str(candidate_path), artifact_path="model")
            results[name] = {"run_id": run.info.run_id, "threshold": threshold,
                             "validation": metrics}
            trained[name] = model

    # Model choice is based exclusively on validation AP. The test is opened once.
    selected = max(results, key=lambda name: (
        results[name]["validation"]["average_precision"],
        results[name]["validation"]["f1"],
    ))
    selected_model = trained[selected]
    selected_threshold = results[selected]["threshold"]
    test_scores = selected_model.predict_proba(data["test"][0])[:, 1]
    test_metrics = classification_metrics(data["test"][1], test_scores, selected_threshold)

    model_dir = root / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "selected_model.joblib"
    joblib.dump({"model": selected_model, "threshold": selected_threshold,
                "features": FEATURES, "dataset_versions": versions,
                "git_commit": revision}, model_path)
    with mlflow.start_run(run_id=results[selected]["run_id"]):
        mlflow.set_tag("selected_model", "true")
        mlflow.log_input(
            mlflow.data.from_pandas(
                frames["test"], source=(root / DATASETS["test"]).as_uri(),
                name="test", digest=versions["test"]["dvc_md5"],
            ), context="test",
        )
        mlflow.log_metrics({f"test_{key}": value for key, value in test_metrics.items()})
        mlflow.log_dict({"threshold": selected_threshold, "metrics": test_metrics},
                        "evaluation/test.json")
        mlflow.log_artifact(str(model_path), artifact_path="selected_model")
        mlflow.sklearn.log_model(
            selected_model, name="selected_sklearn_model",
            input_example=data["train"][0].head(3),
        )

    report = {
        "experiment": EXPERIMENT_NAME,
        "tracking_uri": tracking_uri(root),
        "git_commit": revision,
        "dataset_versions": versions,
        "features": FEATURES,
        "selection_rule": "Highest validation average precision; F1 tie-break",
        "candidates": results,
        "selected_model": selected,
        "selected_run_id": results[selected]["run_id"],
        "test": test_metrics,
        "model_path": "models/selected_model.joblib",
    }
    report_path = root / "reports/model_experiment.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (model_dir / "model_metadata.json").write_text(
        json.dumps({"selected_model": selected, "run_id": results[selected]["run_id"],
                    "threshold": selected_threshold, "features": FEATURES,
                    "dataset_versions": versions, "git_commit": revision}, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "params.yaml")
    args = parser.parse_args()
    report = run_experiment(PROJECT_ROOT, args.config)
    for name, result in report["candidates"].items():
        metrics = result["validation"]
        print(f"{name}: validation AP={metrics['average_precision']:.3f}, "
              f"F1={metrics['f1']:.3f}, recall={metrics['recall']:.3f}, "
              f"threshold={result['threshold']:.3f}")
    test = report["test"]
    print(f"Selected: {report['selected_model']} (run {report['selected_run_id']})")
    print(f"Test: AP={test['average_precision']:.3f}, ROC-AUC={test['roc_auc']:.3f}, "
          f"precision={test['precision']:.3f}, recall={test['recall']:.3f}, "
          f"F1={test['f1']:.3f}; TP={test['tp']}, FP={test['fp']}, "
          f"FN={test['fn']}, TN={test['tn']}")


if __name__ == "__main__":
    main()
