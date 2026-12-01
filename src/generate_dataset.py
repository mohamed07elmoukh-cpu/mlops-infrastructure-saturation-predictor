"""Generate reproducible, temporally coherent server metric datasets.

Run from any directory with ``python src/generate_dataset.py``. The only
look-ahead operation is the construction of the label; predictors use the
current or earlier observations exclusively.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_COLUMNS = [
    "timestamp", "cpu_usage", "ram_usage", "disk_usage",
    "requests_per_sec", "latency_ms", "cpu_trend", "saturation",
]
METRIC_COLUMNS = [
    "cpu_usage", "ram_usage", "disk_usage", "requests_per_sec", "latency_ms",
]


def load_config(path: Path = PROJECT_ROOT / "params.yaml") -> dict:
    """Read and validate the simulation settings."""
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)["simulation"]

    frequency = pd.Timedelta(config["sampling_frequency"])
    horizon = pd.Timedelta(minutes=config["prediction_horizon_minutes"])
    trend_window = pd.Timedelta(minutes=config["trend_window_minutes"])
    if frequency <= pd.Timedelta(0) or pd.Timedelta(days=1) % frequency:
        raise ValueError("sampling_frequency must divide one day exactly")
    if horizon <= pd.Timedelta(0) or horizon % frequency:
        raise ValueError("prediction_horizon_minutes must be a multiple of the frequency")
    if trend_window <= pd.Timedelta(0) or trend_window % frequency:
        raise ValueError("trend_window_minutes must be a multiple of the frequency")
    if config["duration_days"] <= 0 or config["monitoring_duration_days"] <= 0:
        raise ValueError("Dataset durations must be positive")
    if not 0 < config["saturation_threshold"] <= 100:
        raise ValueError("saturation_threshold must be in (0, 100]")
    spikes = config["spikes"]
    if not 0 <= spikes["probability_per_observation"] <= 1:
        raise ValueError("Spike probability must be in [0, 1]")
    if not 1 <= spikes["min_duration_observations"] <= spikes["max_duration_observations"]:
        raise ValueError("Spike durations are invalid")
    if not 0 <= spikes["min_extra_requests_per_sec"] <= spikes["max_extra_requests_per_sec"]:
        raise ValueError("Spike amplitudes are invalid")
    if config["drift"]["traffic_multiplier"] <= 0:
        raise ValueError("Traffic multiplier must be positive")
    pd.Timestamp(config["start_date"])
    return config


def _autoregressive_noise(rng: np.random.Generator, n: int, rho: float, sigma: float) -> np.ndarray:
    """Small persistent perturbations keep adjacent readings related."""
    innovations = rng.normal(0, sigma, n)
    noise = np.empty(n)
    noise[0] = innovations[0]
    for i in range(1, n):
        noise[i] = rho * noise[i - 1] + innovations[i]
    return noise


def _spike_signal(rng: np.random.Generator, n: int, settings: dict) -> np.ndarray:
    """Add occasional, smooth traffic bursts of configurable length and size."""
    signal = np.zeros(n)
    starts = np.flatnonzero(rng.random(n) < settings["probability_per_observation"])
    for start in starts:
        duration = int(rng.integers(
            settings["min_duration_observations"],
            settings["max_duration_observations"] + 1,
        ))
        amplitude = rng.uniform(
            settings["min_extra_requests_per_sec"],
            settings["max_extra_requests_per_sec"],
        )
        pulse = amplitude * np.sin(np.linspace(0, np.pi, duration + 2)[1:-1])
        end = min(start + duration, n)
        signal[start:end] += pulse[: end - start]
    return signal


def simulate_metrics(
    start: pd.Timestamp,
    days: int,
    rng: np.random.Generator,
    config: dict,
    traffic_multiplier: float = 1.0,
    elapsed_days_offset: int = 0,
) -> pd.DataFrame:
    """Simulate one uninterrupted period without constructing any labels."""
    frequency = pd.Timedelta(config["sampling_frequency"])
    n = int(pd.Timedelta(days=days) / frequency)
    timestamps = pd.date_range(start=start, periods=n, freq=frequency)
    hour = timestamps.hour.to_numpy() + timestamps.minute.to_numpy() / 60
    weekend_factor = np.where(timestamps.dayofweek.to_numpy() >= 5, 0.66, 1.0)

    # Two daytime waves and a low nighttime floor; weekends are quieter.
    daily_activity = (
        0.10
        + 0.48 * np.exp(-0.5 * ((hour - 14.0) / 4.1) ** 2)
        + 0.17 * np.exp(-0.5 * ((hour - 9.5) / 2.0) ** 2)
    )
    requests = (
        (12 + 155 * daily_activity * weekend_factor) * traffic_multiplier
        + _spike_signal(rng, n, config["spikes"]) * traffic_multiplier
        + _autoregressive_noise(rng, n, 0.82, 3.4)
    )
    requests = np.clip(requests, 0, None)

    # CPU and RAM react to traffic with inertia rather than changing independently.
    cpu_target = 10 + 0.46 * requests + _autoregressive_noise(rng, n, 0.55, 1.6)
    ram_target = 29 + 0.21 * requests + _autoregressive_noise(rng, n, 0.90, 0.42)
    cpu = np.empty(n)
    ram = np.empty(n)
    cpu[0] = cpu_target[0]
    ram[0] = ram_target[0]
    for i in range(1, n):
        cpu[i] = 0.57 * cpu[i - 1] + 0.43 * cpu_target[i]
        ram[i] = 0.94 * ram[i - 1] + 0.06 * ram_target[i]
    cpu = np.clip(cpu, 0, 100)
    ram = np.clip(ram, 0, 100)

    # Disk occupancy changes slowly. Congestion makes latency nonlinear.
    elapsed_days = elapsed_days_offset + np.arange(n) * frequency / pd.Timedelta(days=1)
    disk = 46 + 0.035 * elapsed_days + 0.08 * np.sin(np.arange(n) / 80)
    disk += _autoregressive_noise(rng, n, 0.94, 0.012)
    latency = (
        15 + 0.24 * requests + 0.12 * ram
        + 0.35 * np.maximum(cpu - 70, 0) ** 1.45
        + _autoregressive_noise(rng, n, 0.55, 1.2)
    )

    return pd.DataFrame({
        "timestamp": timestamps,
        "cpu_usage": cpu,
        "ram_usage": ram,
        "disk_usage": np.clip(disk, 0, 100),
        "requests_per_sec": requests,
        "latency_ms": np.clip(latency, 0, None),
    })


def add_features_and_target(metrics: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Use the past 15 minutes for the trend and the next 15 for the label."""
    frequency = pd.Timedelta(config["sampling_frequency"])
    future_steps = int(pd.Timedelta(minutes=config["prediction_horizon_minutes"]) / frequency)
    past_steps = int(pd.Timedelta(minutes=config["trend_window_minutes"]) / frequency)
    if len(metrics) <= past_steps + future_steps:
        raise ValueError("Simulation is too short for past trend and future target")
    frame = metrics.copy()
    frame["cpu_trend"] = frame["cpu_usage"] - frame["cpu_usage"].shift(past_steps)
    future_cpu = pd.concat(
        [frame["cpu_usage"].shift(-i) for i in range(1, future_steps + 1)], axis=1
    )
    future_max = future_cpu.max(axis=1, skipna=False)
    frame["saturation"] = np.where(
        future_max.notna(),
        (future_max >= config["saturation_threshold"]).astype(int),
        np.nan,
    )
    frame = frame.dropna(subset=["cpu_trend", "saturation"]).reset_index(drop=True)
    frame["saturation"] = frame["saturation"].astype("int8")
    return frame[DATA_COLUMNS]


def generate_all_datasets(config: dict) -> dict[str, pd.DataFrame]:
    """Create independent train/evaluation, stable, and traffic-drift periods."""
    start = pd.Timestamp(config["start_date"])
    main_days = config["duration_days"]
    monitor_days = config["monitoring_duration_days"]
    seeds = np.random.SeedSequence(config["seed"]).spawn(3)
    definitions = (
        ("main", 0, main_days, 1.0),
        ("stable", main_days, monitor_days, 1.0),
        ("drift", main_days + monitor_days, monitor_days,
         config["drift"]["traffic_multiplier"]),
    )
    result = {}
    for child_seed, (name, offset, days, multiplier) in zip(seeds, definitions):
        metrics = simulate_metrics(
            start + pd.Timedelta(days=offset), days,
            np.random.default_rng(child_seed), config, multiplier, offset,
        )
        result[name] = add_features_and_target(metrics, config)
    return result


def verify_dataset(frame: pd.DataFrame, config: dict) -> None:
    """Check the saved dataset's basic structure and admissible values."""
    if list(frame.columns) != DATA_COLUMNS or frame.isna().any().any():
        raise ValueError("Missing, unexpected, or null columns")
    timestamps = pd.to_datetime(frame["timestamp"])
    if timestamps.duplicated().any() or not timestamps.is_monotonic_increasing:
        raise ValueError("Timestamps must be unique and chronological")
    if not timestamps.diff().dropna().eq(pd.Timedelta(config["sampling_frequency"])).all():
        raise ValueError("Timestamps must have the configured frequency")
    for name in ("cpu_usage", "ram_usage", "disk_usage"):
        if not frame[name].between(0, 100).all():
            raise ValueError(f"{name} is outside [0, 100]")
    if (frame[["requests_per_sec", "latency_ms"]] < 0).any().any():
        raise ValueError("Traffic and latency must be nonnegative")
    if set(frame["saturation"].unique()) != {0, 1}:
        raise ValueError("Both target classes must be present")
    frequency = pd.Timedelta(config["sampling_frequency"])
    past_steps = int(pd.Timedelta(minutes=config["trend_window_minutes"]) / frequency)
    future_steps = int(pd.Timedelta(minutes=config["prediction_horizon_minutes"]) / frequency)
    # Boundary rows need observations trimmed from the CSV.
    # Their exact provenance is additionally checked against the full simulation in tests.
    observed_trend = frame["cpu_usage"] - frame["cpu_usage"].shift(past_steps)
    if not np.allclose(frame["cpu_trend"].iloc[past_steps:], observed_trend.iloc[past_steps:]):
        raise ValueError("cpu_trend is inconsistent with past CPU readings")
    available_future = pd.concat(
        [frame["cpu_usage"].shift(-i) for i in range(1, future_steps + 1)], axis=1
    ).max(axis=1, skipna=False)
    expected = (available_future.iloc[:-future_steps] >= config["saturation_threshold"]).astype(int)
    if not np.array_equal(frame["saturation"].iloc[:-future_steps], expected):
        raise ValueError("saturation is inconsistent with future CPU readings")


def print_report(name: str, frame: pd.DataFrame) -> None:
    """Print dimensions, descriptive statistics, correlations and class counts."""
    print(f"\n{name}: {frame.shape[0]} rows x {frame.shape[1]} columns")
    print("Descriptive statistics:")
    print(frame[METRIC_COLUMNS + ["cpu_trend"]].describe().round(2).to_string())
    print("Correlations:")
    print(frame[METRIC_COLUMNS + ["cpu_trend", "saturation"]].corr().round(2).to_string())
    print("Class distribution:")
    counts = frame["saturation"].value_counts().sort_index()
    for label, count in counts.items():
        print(f"  {label}: {count} ({count / len(frame):.2%})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "params.yaml")
    parser.add_argument("--seed", type=int, help="Override the configured seed")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    datasets = generate_all_datasets(config)
    destinations = {
        "main": PROJECT_ROOT / "data/raw/server_metrics.csv",
        "stable": PROJECT_ROOT / "data/monitoring/stable_metrics.csv",
        "drift": PROJECT_ROOT / "data/monitoring/drift_metrics.csv",
    }
    for name, frame in datasets.items():
        verify_dataset(frame, config)
        path = destinations[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False, date_format="%Y-%m-%d %H:%M:%S",
                     lineterminator="\r\n")
        print(f"Saved: {path}")
        print_report(name, frame)


if __name__ == "__main__":
    main()
