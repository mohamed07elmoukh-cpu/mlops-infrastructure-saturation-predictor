"""Basic behavior of the registered model's prediction contract."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.register_model import SaturationModel  # noqa: E402
from src.train_model import FEATURES  # noqa: E402


class FakeEstimator:
    def predict_proba(self, frame):
        probabilities = frame[FEATURES[0]].to_numpy()
        return np.column_stack([1 - probabilities, probabilities])


def test_registered_model_keeps_threshold_and_feature_order():
    frame = pd.DataFrame({name: [0.2, 0.8] for name in reversed(FEATURES)})
    model = SaturationModel(FakeEstimator(), threshold=0.6, features=FEATURES)
    result = model.predict(None, frame)
    assert result.columns.tolist() == ["saturation_probability", "saturation"]
    assert result["saturation_probability"].tolist() == pytest.approx([0.2, 0.8])
    assert result["saturation"].tolist() == [0, 1]
    with pytest.raises(ValueError, match="Missing model features"):
        model.predict(None, frame.drop(columns=FEATURES[-1]))
