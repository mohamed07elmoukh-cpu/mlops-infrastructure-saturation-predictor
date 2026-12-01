"""Send clearly synthetic requests to the local API to exercise monitoring charts."""

from __future__ import annotations

import argparse
import json
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

if __package__:
    from .generate_dataset import PROJECT_ROOT, generate_all_datasets, load_config
else:
    from generate_dataset import PROJECT_ROOT, generate_all_datasets, load_config


FEATURES = ("cpu_usage", "ram_usage", "disk_usage", "requests_per_sec",
            "latency_ms", "cpu_trend")


def post_json(base_url: str, endpoint: str, payload: dict) -> dict:
    request = Request(
        f"{base_url.rstrip('/')}{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=10) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"{endpoint} returned HTTP {exc.code}: "
                           f"{exc.read().decode('utf-8')}") from exc


def send_demo_traffic(base_url: str, count: int, interval: float, seed: int,
                      feedback_every: int) -> dict:
    """Send a stable–drift–stable sequence with synthetic historical labels."""
    if count < 3 or interval < 0 or feedback_every < 0:
        raise ValueError("count >= 3, interval >= 0 and feedback_every >= 0 are required")
    rng = np.random.default_rng(seed)
    frames = generate_all_datasets(load_config(PROJECT_ROOT / "params.yaml"))
    predictions = {"0": 0, "1": 0}
    feedbacks = 0
    for index in range(count):
        source = "drift" if count // 3 <= index < 2 * count // 3 else "stable"
        frame = frames[source]
        row = frame.iloc[int(rng.integers(len(frame)))]
        payload = {name: float(row[name]) for name in FEATURES}
        result = post_json(base_url, "/predict", payload)
        predictions[str(result["saturation"])] += 1
        if feedback_every and index % feedback_every == 0:
            post_json(base_url, "/feedback", {
                "prediction_id": result["prediction_id"],
                "actual_saturation": int(row["saturation"]),
            })
            feedbacks += 1
        if interval and index < count - 1:
            time.sleep(interval)
    return {"predictions": predictions, "feedbacks": feedbacks, "total": count}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--interval-seconds", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--feedback-every", type=int, default=2,
                        help="Send a synthetic outcome for every Nth prediction; 0 disables feedback")
    args = parser.parse_args()
    result = send_demo_traffic(args.api_url, args.count, args.interval_seconds,
                               args.seed, args.feedback_every)
    print("Synthetic demo traffic completed:", json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
