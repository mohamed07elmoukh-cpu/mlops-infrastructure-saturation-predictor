"""Validate exported CSVs and write a deterministic data-quality manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

if __package__:
    from .generate_dataset import DATA_COLUMNS, METRIC_COLUMNS, PROJECT_ROOT, load_config, verify_dataset
    from .split_dataset import load_split_config
else:
    from generate_dataset import DATA_COLUMNS, METRIC_COLUMNS, PROJECT_ROOT, load_config, verify_dataset
    from split_dataset import load_split_config


DATASETS = {
    "main": "data/raw/server_metrics.csv",
    "stable": "data/monitoring/stable_metrics.csv",
    "drift": "data/monitoring/drift_metrics.csv",
    "train": "data/processed/train.csv",
    "validation": "data/processed/validation.csv",
    "test": "data/processed/test.csv",
}
OUTLIER_COLUMNS = ("cpu_usage", "ram_usage", "requests_per_sec", "latency_ms")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_and_validate(path: Path, simulation: dict, quality: dict) -> pd.DataFrame:
    """Reject schema errors, nonfinite values and implausible physical ranges."""
    frame = pd.read_csv(path)
    if list(frame.columns) != DATA_COLUMNS:
        raise ValueError(f"{path}: unexpected schema")
    try:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{path}: invalid timestamp") from exc
    for column in METRIC_COLUMNS + ["cpu_trend"]:
        if not pd.api.types.is_float_dtype(frame[column]):
            raise ValueError(f"{path}: {column} must be a decimal number")
    if not pd.api.types.is_integer_dtype(frame["saturation"]):
        raise ValueError(f"{path}: saturation must be an integer")
    if not np.isfinite(frame[METRIC_COLUMNS + ["cpu_trend", "saturation"]].to_numpy()).all():
        raise ValueError(f"{path}: nonfinite numeric value")
    verify_dataset(frame, simulation)
    if (frame["requests_per_sec"] > quality["max_requests_per_sec"]).any():
        raise ValueError(f"{path}: traffic exceeds configured plausibility limit")
    if (frame["latency_ms"] > quality["max_latency_ms"]).any():
        raise ValueError(f"{path}: latency exceeds configured plausibility limit")
    if not frame["cpu_trend"].between(-100, 100).all():
        raise ValueError(f"{path}: cpu_trend is outside [-100, 100]")
    return frame


def robust_outlier_counts(frame: pd.DataFrame, baseline: pd.DataFrame, threshold: float) -> dict:
    """Flag unusual points relative to the main period without deleting real spikes."""
    result = {}
    for column in OUTLIER_COLUMNS:
        median = baseline[column].median()
        mad = (baseline[column] - median).abs().median()
        if mad == 0:
            result[column] = 0
        else:
            score = 0.6745 * (frame[column] - median).abs() / mad
            result[column] = int((score > threshold).sum())
    return result


def check_split_provenance(frames: dict, simulation: dict, split: dict) -> dict:
    """Ensure split rows come unchanged from the main CSV and respect embargoes."""
    main = frames["main"]
    parts = [frames[name] for name in ("train", "validation", "test")]
    frequency = pd.Timedelta(simulation["sampling_frequency"])
    gap_rows = int((pd.Timedelta(minutes=split["embargo_minutes"])
                    + pd.Timedelta(minutes=simulation["trend_window_minutes"])) / frequency)
    available = len(main) - 2 * gap_rows
    expected_lengths = (
        int(available * split["train_fraction"]),
        int(available * split["validation_fraction"]),
    )
    expected_lengths += (available - sum(expected_lengths),)
    if tuple(len(part) for part in parts) != expected_lengths:
        raise ValueError("Split sizes do not match configured fractions")
    for part in parts:
        source_rows = main.loc[main["timestamp"].isin(part["timestamp"])].reset_index(drop=True)
        pd.testing.assert_frame_equal(source_rows, part.reset_index(drop=True), check_dtype=False, atol=1e-12)
    for left, right in zip(parts, parts[1:]):
        if right["timestamp"].iloc[0] - left["timestamp"].iloc[-1] != (gap_rows + 1) * frequency:
            raise ValueError("Split boundary does not have the configured embargo")
        last_label_cpu = left["timestamp"].iloc[-1] + pd.Timedelta(
            minutes=simulation["prediction_horizon_minutes"])
        first_trend_cpu = right["timestamp"].iloc[0] - pd.Timedelta(
            minutes=simulation["trend_window_minutes"])
        if last_label_cpu >= first_trend_cpu:
            raise ValueError("Future label and past trend windows overlap across a split")
    return {"embargo_minutes": split["embargo_minutes"], "omitted_rows_per_boundary": gap_rows,
            "available_rows": available}


def make_report(root: Path, config_path: Path) -> dict:
    simulation = load_config(config_path)
    split = load_split_config(config_path)
    with config_path.open(encoding="utf-8") as handle:
        quality = yaml.safe_load(handle)["quality"]
    if any(quality[key] <= 0 for key in
           ("max_requests_per_sec", "max_latency_ms", "modified_z_threshold")):
        raise ValueError("Quality limits must be positive")
    frames = {name: read_and_validate(root / relative, simulation, quality)
              for name, relative in DATASETS.items()}
    if not (frames["main"].timestamp.max() < frames["stable"].timestamp.min()
            < frames["stable"].timestamp.max() < frames["drift"].timestamp.min()):
        raise ValueError("Main and monitoring periods overlap or are out of order")
    provenance = check_split_provenance(frames, simulation, split)
    report = {
        "configuration_sha256": sha256(config_path),
        "split": provenance,
        "datasets": {},
    }
    for name, frame in frames.items():
        counts = frame["saturation"].value_counts().sort_index()
        report["datasets"][name] = {
            "path": DATASETS[name],
            "sha256": sha256(root / DATASETS[name]),
            "rows": len(frame),
            "columns": len(frame.columns),
            "first_timestamp": frame.timestamp.iloc[0].isoformat(),
            "last_timestamp": frame.timestamp.iloc[-1].isoformat(),
            "class_counts": {str(label): int(counts[label]) for label in (0, 1)},
            "positive_rate": round(float(counts[1] / len(frame)), 6),
            "robust_outliers_vs_main": robust_outlier_counts(
                frame, frames["main"], quality["modified_z_threshold"]
            ),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "params.yaml")
    args = parser.parse_args()
    report = make_report(PROJECT_ROOT, args.config)
    path = PROJECT_ROOT / "reports/data_quality.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, item in report["datasets"].items():
        print(f"{name}: {item['rows']} rows, classes={item['class_counts']}, "
              f"robust outliers={item['robust_outliers_vs_main']}")
    print(f"Validated 6 datasets; report saved to {path}")


if __name__ == "__main__":
    main()
