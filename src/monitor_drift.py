"""Compare current model inputs with training inputs using Evidently OSS."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

if __package__:
    from .generate_dataset import PROJECT_ROOT, generate_all_datasets, load_config
    from .split_dataset import chronological_split, load_split_config
else:
    from generate_dataset import PROJECT_ROOT, generate_all_datasets, load_config
    from split_dataset import chronological_split, load_split_config


FEATURES = ["cpu_usage", "ram_usage", "disk_usage", "requests_per_sec",
            "latency_ms", "cpu_trend"]


def feature_digest(frame: pd.DataFrame) -> str:
    """Hash model inputs consistently whether read from CSV or regenerated."""
    canonical = frame[FEATURES].to_csv(index=False, float_format="%.8f", lineterminator="\n")
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def source_frame(source: str, root: Path, db: Path | None, max_rows: int) -> tuple[pd.DataFrame, str, str]:
    """Return features, source digest and latest observation time."""
    paths = {
        "reference": root / "data/processed/train.csv",
        "stable": root / "data/monitoring/stable_metrics.csv",
        "drift": root / "data/monitoring/drift_metrics.csv",
    }
    if source in paths and paths[source].is_file():
        path = paths[source]
        frame = pd.read_csv(path)
        last_time = str(frame["timestamp"].iloc[-1])
    elif source in paths:
        simulation = load_config(root / "params.yaml")
        generated = generate_all_datasets(simulation)
        frame = (chronological_split(generated["main"], simulation,
                                     load_split_config(root / "params.yaml"))["train"]
                 if source == "reference" else generated[source])
        last_time = str(frame["timestamp"].iloc[-1])
    elif source == "api":
        if db is None or not db.is_file():
            raise ValueError("Feedback SQLite database is unavailable")
        with sqlite3.connect(db) as connection:
            rows = connection.execute(
                "SELECT predicted_at, features_json FROM predictions "
                "ORDER BY predicted_at DESC LIMIT ?", (max_rows,),
            ).fetchall()
        if not rows:
            raise ValueError("No production predictions are recorded yet")
        rows.reverse()
        frame = pd.DataFrame([json.loads(item[1]) for item in rows])
        last_time = rows[-1][0]
    else:
        raise ValueError(f"Unknown source: {source}")
    if not set(FEATURES).issubset(frame.columns):
        raise ValueError(f"{source} is missing model features")
    features = frame[FEATURES].copy()
    if features.isna().any().any() or not all(pd.api.types.is_numeric_dtype(features[name])
                                             for name in FEATURES):
        raise ValueError(f"{source} contains missing or nonnumeric model features")
    return features, feature_digest(features), last_time


def extract_summary(snapshot: dict, share_threshold: float) -> dict:
    """Extract the preset's aggregate and per-feature drift results."""
    aggregate = None
    features = {}
    for metric in snapshot.get("metrics", []):
        name = metric.get("metric_name", "")
        if name.startswith("DriftedColumnsCount"):
            aggregate = metric["value"]
        elif name.startswith("ValueDrift"):
            config = metric["config"]
            score = float(metric["value"])
            threshold = float(config["threshold"])
            features[config["column"]] = {
                "score": score,
                "threshold": threshold,
                "method": config["method"],
                "drifted": score > threshold,
            }
    if aggregate is None or set(features) != set(FEATURES):
        raise ValueError("Evidently did not return all expected drift metrics")
    count = int(aggregate["count"])
    share = float(aggregate["share"])
    return {"drifted_features": count, "total_features": len(FEATURES),
            "drift_share": share, "drift_detected": share >= share_threshold,
            "features": features}


def write_summary(path: Path, reference_sha256: str, source: str, result: dict) -> None:
    """Atomically update the summary scraped by the API's Prometheus endpoint."""
    summary = {"reference_sha256": reference_sha256, "batches": {}}
    if path.is_file():
        prior = json.loads(path.read_text(encoding="utf-8"))
        if prior.get("reference_sha256") == reference_sha256:
            summary["batches"] = prior.get("batches", {})
    summary["batches"][source] = result
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def run_drift(source: str, root: Path = PROJECT_ROOT, db: Path | None = None,
              output_dir: Path | None = None) -> dict:
    """Generate one HTML/JSON report and update its concise metrics summary."""
    with (root / "params.yaml").open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)["monitoring"]
    if not 0 < config["drift_share_threshold"] <= 1:
        raise ValueError("drift_share_threshold must be in (0, 1]")
    reference, reference_hash, _ = source_frame("reference", root, None,
                                                 config["max_production_rows"])
    current, current_hash, last_time = source_frame(
        source, root, db, config["max_production_rows"]
    )
    if source == "api" and len(current) < config["min_production_rows"]:
        raise ValueError(f"Only {len(current)} production rows; "
                         f"need at least {config['min_production_rows']}")
    definition = DataDefinition(numerical_columns=FEATURES)
    report = Report([DataDriftPreset(columns=FEATURES,
                                     drift_share=config["drift_share_threshold"])])
    timestamp = datetime.fromisoformat(last_time)
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    else:
        timestamp = timestamp.astimezone(timezone.utc)
    snapshot = report.run(
        Dataset.from_pandas(current, data_definition=definition),
        Dataset.from_pandas(reference, data_definition=definition),
        timestamp=timestamp,
    )
    result = extract_summary(snapshot.dict(), config["drift_share_threshold"])
    result.update({"rows": len(current), "reference_rows": len(reference),
                   "current_sha256": current_hash, "latest_observation": last_time})
    output_dir = output_dir or root / "reports/drift"
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(output_dir / f"{source}.html"))
    snapshot.save_json(str(output_dir / f"{source}.json"))
    write_summary(output_dir / "summary.json", reference_hash, source, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("all", "stable", "drift", "api"), default="all")
    parser.add_argument("--db", type=Path, default=PROJECT_ROOT / "state/feedback.db")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/drift")
    parser.add_argument("--interval-seconds", type=int, default=0,
                        help="Repeat production checks at this interval; 0 runs once")
    args = parser.parse_args()
    if args.interval_seconds < 0:
        parser.error("--interval-seconds must be nonnegative")
    sources = ("stable", "drift") if args.source == "all" else (args.source,)
    while True:
        try:
            for source in sources:
                result = run_drift(source, PROJECT_ROOT, args.db, args.output_dir)
                print(f"{source}: {result['drifted_features']}/{result['total_features']} "
                      f"features drifted; dataset drift={result['drift_detected']}; "
                      f"rows={result['rows']}", flush=True)
        except (ValueError, OSError, sqlite3.Error) as exc:
            if not args.interval_seconds:
                raise
            print(f"Drift check deferred: {exc}", flush=True)
        if not args.interval_seconds:
            break
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
