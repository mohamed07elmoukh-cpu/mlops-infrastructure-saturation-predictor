"""Checks for data integrity, label timing, drift, and deterministic generation."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.generate_dataset import (  # noqa: E402
    DATA_COLUMNS,
    add_features_and_target,
    generate_all_datasets,
    load_config,
    simulate_metrics,
    verify_dataset,
)


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def datasets(config):
    return generate_all_datasets(config)


@pytest.mark.parametrize("name,relative_path", [
    ("main", "data/raw/server_metrics.csv"),
    ("stable", "data/monitoring/stable_metrics.csv"),
    ("drift", "data/monitoring/drift_metrics.csv"),
])
def test_saved_csv_matches_generator_and_is_valid(name, relative_path, datasets, config):
    path = ROOT / relative_path
    assert path.is_file()
    saved = pd.read_csv(path, parse_dates=["timestamp"])
    generated = datasets[name]
    assert list(saved.columns) == DATA_COLUMNS
    pd.testing.assert_frame_equal(saved, generated, check_dtype=False, atol=1e-12)
    verify_dataset(saved, config)
    assert not saved.isna().any().any()
    assert saved["timestamp"].is_unique
    assert saved["timestamp"].is_monotonic_increasing
    assert set(saved["saturation"]) == {0, 1}


def test_shapes_periods_and_nonduplicated_observations(datasets, config):
    frequency = pd.Timedelta(config["sampling_frequency"])
    observations_per_day = int(pd.Timedelta(days=1) / frequency)
    past_steps = int(pd.Timedelta(minutes=config["trend_window_minutes"]) / frequency)
    future_steps = int(pd.Timedelta(minutes=config["prediction_horizon_minutes"]) / frequency)
    expected_main = config["duration_days"] * observations_per_day - past_steps - future_steps
    expected_monitor = config["monitoring_duration_days"] * observations_per_day - past_steps - future_steps
    assert len(datasets["main"]) == expected_main
    assert len(datasets["stable"]) == expected_monitor
    assert len(datasets["drift"]) == expected_monitor
    assert datasets["main"]["timestamp"].max() < datasets["stable"]["timestamp"].min()
    assert datasets["stable"]["timestamp"].max() < datasets["drift"]["timestamp"].min()
    combined = pd.concat([data["timestamp"] for data in datasets.values()])
    assert combined.is_unique


def test_labels_and_trend_match_full_simulation(config):
    metrics = simulate_metrics(
        pd.Timestamp(config["start_date"]), config["duration_days"],
        np.random.default_rng(12345), config,
    )
    labeled = add_features_and_target(metrics, config)
    frequency = pd.Timedelta(config["sampling_frequency"])
    past_steps = int(pd.Timedelta(minutes=config["trend_window_minutes"]) / frequency)
    future_steps = int(pd.Timedelta(minutes=config["prediction_horizon_minutes"]) / frequency)
    expected_trend = metrics["cpu_usage"] - metrics["cpu_usage"].shift(past_steps)
    expected_future = pd.concat(
        [metrics["cpu_usage"].shift(-i) for i in range(1, future_steps + 1)], axis=1
    ).max(axis=1, skipna=False)
    expected_labels = (expected_future >= config["saturation_threshold"]).astype("int8")
    np.testing.assert_allclose(
        labeled["cpu_trend"], expected_trend.iloc[past_steps:-future_steps], rtol=0, atol=1e-12
    )
    np.testing.assert_array_equal(labeled["saturation"], expected_labels.iloc[past_steps:-future_steps])
    assert labeled["timestamp"].iloc[0] == metrics["timestamp"].iloc[past_steps]
    assert labeled["timestamp"].iloc[-1] == metrics["timestamp"].iloc[-future_steps - 1]


def test_reproducibility_and_seed_sensitivity(config, datasets):
    same_seed = generate_all_datasets(config)
    for name in datasets:
        pd.testing.assert_frame_equal(datasets[name], same_seed[name])
    changed_config = {**config, "seed": config["seed"] + 1}
    different_seed = generate_all_datasets(changed_config)
    for name in datasets:
        assert not datasets[name]["cpu_usage"].equals(different_seed[name]["cpu_usage"])


def test_expected_patterns_and_distribution_shift(datasets):
    main = datasets["main"]
    hours = main["timestamp"].dt.hour
    daytime = main.loc[hours.between(9, 17), "requests_per_sec"].mean()
    nighttime = main.loc[hours.between(0, 5), "requests_per_sec"].mean()
    weekday = main.loc[main["timestamp"].dt.dayofweek < 5, "requests_per_sec"].mean()
    weekend = main.loc[main["timestamp"].dt.dayofweek >= 5, "requests_per_sec"].mean()
    assert daytime > 2 * nighttime
    assert weekday > weekend
    assert main["requests_per_sec"].corr(main["cpu_usage"]) > 0.7
    assert main["requests_per_sec"].corr(main["ram_usage"]) > 0.6
    assert main["requests_per_sec"].corr(main["latency_ms"]) > 0.7
    stable_mean = datasets["stable"]["requests_per_sec"].mean()
    drift_mean = datasets["drift"]["requests_per_sec"].mean()
    assert drift_mean > 1.4 * stable_mean
    assert datasets["drift"]["cpu_usage"].mean() > datasets["stable"]["cpu_usage"].mean()


def test_label_not_current_cpu_threshold(datasets, config):
    main = datasets["main"]
    current_high = main["cpu_usage"] >= config["saturation_threshold"]
    # Forecast targets include build-up and cooldown windows, unlike a current-state rule.
    assert ((main["saturation"] == 1) & ~current_high).any()
    assert ((main["saturation"] == 0) & current_high).any()
