"""Rebuild the six CSVs in memory and compare their bytes with DVC versions."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pandas as pd
import yaml

if __package__:
    from .generate_dataset import PROJECT_ROOT, generate_all_datasets, load_config
    from .split_dataset import chronological_split, load_split_config
    from .validate_data import DATASETS
else:
    from generate_dataset import PROJECT_ROOT, generate_all_datasets, load_config
    from split_dataset import chronological_split, load_split_config
    from validate_data import DATASETS


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, date_format="%Y-%m-%d %H:%M:%S",
                        lineterminator="\r\n").encode("utf-8")


def expected_dvc_md5(root: Path, relative_path: str) -> str:
    with (root / f"{relative_path}.dvc").open(encoding="utf-8") as handle:
        pointer = yaml.safe_load(handle)
    return pointer["outs"][0]["md5"]


def verify_reproducibility(root: Path = PROJECT_ROOT) -> dict[str, str]:
    simulation = load_config(root / "params.yaml")
    split_config = load_split_config(root / "params.yaml")
    generated = generate_all_datasets(simulation)
    main_csv = csv_bytes(generated["main"])
    # The production split reads the serialized CSV, so emulate that round-trip.
    main_round_trip = pd.read_csv(io.BytesIO(main_csv), parse_dates=["timestamp"])
    parts = chronological_split(main_round_trip, simulation, split_config)
    frames = {**generated, **parts}
    versions = {}
    for name, relative_path in DATASETS.items():
        actual = hashlib.md5(csv_bytes(frames[name])).hexdigest()
        expected = expected_dvc_md5(root, relative_path)
        if actual != expected:
            raise ValueError(f"{name} is not byte-reproducible: {actual} != {expected}")
        versions[name] = actual
    return versions


if __name__ == "__main__":
    for name, digest in verify_reproducibility().items():
        print(f"{name}: {digest}")
