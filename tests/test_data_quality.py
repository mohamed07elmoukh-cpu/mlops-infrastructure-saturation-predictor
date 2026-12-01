"""Quality gates and chronological split provenance."""

import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.generate_dataset import load_config  # noqa: E402
from src.split_dataset import chronological_split, load_split_config  # noqa: E402
from src.validate_data import (  # noqa: E402
    DATASETS, check_split_provenance, make_report, read_and_validate, sha256,
)


@pytest.fixture(scope="module")
def settings():
    with (ROOT / "params.yaml").open(encoding="utf-8") as handle:
        all_settings = yaml.safe_load(handle)
    return load_config(), load_split_config(), all_settings["quality"]


@pytest.fixture(scope="module")
def frames(settings):
    simulation, _, quality = settings
    return {name: read_and_validate(ROOT / path, simulation, quality)
            for name, path in DATASETS.items()}


def test_all_saved_files_have_valid_schema_types_ranges_and_classes(frames):
    assert set(frames) == {"main", "stable", "drift", "train", "validation", "test"}
    for frame in frames.values():
        assert frame["timestamp"].is_unique
        assert frame["timestamp"].is_monotonic_increasing
        assert not frame.isna().any().any()
        assert set(frame["saturation"]) == {0, 1}
        for column in ("cpu_usage", "ram_usage", "disk_usage"):
            assert frame[column].between(0, 100).all()


def test_split_sizes_embargo_and_source_rows(frames, settings):
    simulation, split, _ = settings
    provenance = check_split_provenance(frames, simulation, split)
    assert provenance["omitted_rows_per_boundary"] == 6
    assert [len(frames[name]) for name in ("train", "validation", "test")] == [6035, 1293, 1294]
    assert sum(len(frames[name]) for name in ("train", "validation", "test")) + 12 == len(frames["main"])
    for before, after in (("train", "validation"), ("validation", "test")):
        last_label_cpu = frames[before].timestamp.max() + pd.Timedelta(minutes=15)
        first_trend_cpu = frames[after].timestamp.min() - pd.Timedelta(minutes=15)
        assert last_label_cpu < first_trend_cpu
    generated = chronological_split(frames["main"], simulation, split)
    for name, part in generated.items():
        pd.testing.assert_frame_equal(part, frames[name], check_dtype=False, atol=1e-12)


def test_quality_manifest_matches_files_and_is_reproducible():
    first = make_report(ROOT, ROOT / "params.yaml")
    assert first == make_report(ROOT, ROOT / "params.yaml")
    with (ROOT / "reports/data_quality.json").open(encoding="utf-8") as handle:
        import json
        saved = json.load(handle)
    assert saved == first
    assert saved["configuration_sha256"] == sha256(ROOT / "params.yaml")
    for name, relative_path in DATASETS.items():
        assert saved["datasets"][name]["sha256"] == sha256(ROOT / relative_path)
        assert min(saved["datasets"][name]["class_counts"].values()) > 0
    assert (saved["datasets"]["drift"]["robust_outliers_vs_main"]["latency_ms"]
            > saved["datasets"]["stable"]["robust_outliers_vs_main"]["latency_ms"])


@pytest.mark.parametrize("mutation", ["bad_type", "missing", "duplicate_time", "cpu_out_of_bounds", "implausible_traffic"])
def test_validator_rejects_corrupted_csv(tmp_path, frames, settings, mutation):
    simulation, _, quality = settings
    frame = frames["main"].copy()
    if mutation == "bad_type":
        frame["cpu_usage"] = frame["cpu_usage"].astype(object)
        frame.loc[10, "cpu_usage"] = "invalid"
    elif mutation == "missing":
        frame.loc[10, "ram_usage"] = float("nan")
    elif mutation == "duplicate_time":
        frame.loc[10, "timestamp"] = frame.loc[9, "timestamp"]
    elif mutation == "cpu_out_of_bounds":
        frame.loc[10, "cpu_usage"] = 101.0
    else:
        frame.loc[10, "requests_per_sec"] = quality["max_requests_per_sec"] + 1
    path = tmp_path / "corrupted.csv"
    frame.to_csv(path, index=False)
    with pytest.raises((ValueError, AssertionError)):
        read_and_validate(path, simulation, quality)
