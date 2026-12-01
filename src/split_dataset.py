"""Create chronological 70/15/15 splits with a 15-minute embargo."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

if __package__:
    from .generate_dataset import PROJECT_ROOT, load_config, verify_dataset
else:
    from generate_dataset import PROJECT_ROOT, load_config, verify_dataset


def load_split_config(path: Path = PROJECT_ROOT / "params.yaml") -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    split = config["split"]
    fractions = [split[key] for key in ("train_fraction", "validation_fraction", "test_fraction")]
    if any(not 0 < value < 1 for value in fractions) or abs(sum(fractions) - 1) > 1e-10:
        raise ValueError("Split fractions must be positive and sum to 1")
    frequency = pd.Timedelta(config["simulation"]["sampling_frequency"])
    embargo = pd.Timedelta(minutes=split["embargo_minutes"])
    horizon = pd.Timedelta(minutes=config["simulation"]["prediction_horizon_minutes"])
    if embargo < horizon or embargo % frequency:
        raise ValueError("Embargo must cover the prediction horizon and be a multiple of frequency")
    return split


def chronological_split(frame: pd.DataFrame, simulation: dict, split: dict) -> dict[str, pd.DataFrame]:
    """Allocate percentages after purging future-label and past-trend overlap."""
    verify_dataset(frame, simulation)
    frequency = pd.Timedelta(simulation["sampling_frequency"])
    # One embargo covers the previous label's future horizon. The additional
    # lookback keeps the next split's first trend from reusing that same CPU.
    gap_rows = int((pd.Timedelta(minutes=split["embargo_minutes"])
                    + pd.Timedelta(minutes=simulation["trend_window_minutes"])) / frequency)
    available = len(frame) - 2 * gap_rows
    if available < 3:
        raise ValueError("Not enough observations after the two embargoes")
    train_n = int(available * split["train_fraction"])
    validation_n = int(available * split["validation_fraction"])
    test_n = available - train_n - validation_n
    if min(train_n, validation_n, test_n) <= 0:
        raise ValueError("All splits must contain at least one observation")
    validation_start = train_n + gap_rows
    test_start = validation_start + validation_n + gap_rows
    result = {
        "train": frame.iloc[:train_n].reset_index(drop=True),
        "validation": frame.iloc[validation_start:validation_start + validation_n].reset_index(drop=True),
        "test": frame.iloc[test_start:].reset_index(drop=True),
    }
    for part in result.values():
        verify_dataset(part, simulation)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "params.yaml")
    args = parser.parse_args()
    simulation = load_config(args.config)
    split = load_split_config(args.config)
    source = PROJECT_ROOT / "data/raw/server_metrics.csv"
    frame = pd.read_csv(source, parse_dates=["timestamp"])
    parts = chronological_split(frame, simulation, split)
    destination = PROJECT_ROOT / "data/processed"
    destination.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        path = destination / f"{name}.csv"
        part.to_csv(path, index=False, date_format="%Y-%m-%d %H:%M:%S",
                    lineterminator="\r\n")
        print(f"{name}: {len(part)} rows, {part.timestamp.min()} to {part.timestamp.max()}, "
              f"positive={int(part.saturation.sum())}; saved {path}")
    frequency = pd.Timedelta(simulation["sampling_frequency"])
    gap_rows = int((pd.Timedelta(minutes=split["embargo_minutes"])
                    + pd.Timedelta(minutes=simulation["trend_window_minutes"])) / frequency)
    print(f"Boundary purge: {split['embargo_minutes']} minutes embargo + "
          f"{simulation['trend_window_minutes']} minutes lookback "
          f"= {gap_rows} omitted observations at each boundary")


if __name__ == "__main__":
    main()
