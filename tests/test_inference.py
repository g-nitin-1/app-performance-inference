from __future__ import annotations

from pathlib import Path

import numpy as np

from netqoe import inference

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sample_packets.csv"


class ConstantModel:
    def __init__(self, feature_count: int, value: float) -> None:
        self.n_features_in_ = feature_count
        self.value = value

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        assert matrix.shape == (1, self.n_features_in_)
        return np.asarray([self.value])


def test_prediction_contract_and_bounds(monkeypatch) -> None:
    models = {
        "avg_resolution": ConstantModel(27, 720.0),
        "rebuffering_ratio": ConstantModel(40, -0.2),
        "startup_latency": ConstantModel(17, 1.5),
        "bitrate_switches_per_second": ConstantModel(16, 0.04),
    }
    monkeypatch.setattr(inference, "load_models", lambda *args, **kwargs: models)

    result = inference.predict(SAMPLE)

    assert result["predictions"] == {
        "average_resolution_p": 720.0,
        "rebuffering_ratio": 0.0,
        "startup_latency_s": 1.5,
        "bitrate_switches_per_second": 0.04,
    }
    assert result["packet_summary"]["payload_packets"] == 20
    assert result["model_dataset"] == "benchmark-v2"


def test_model_manifest_matches_runtime_contract() -> None:
    manifest = inference.load_manifest()

    assert manifest["training_environment"]["scikit_learn"] == "1.8.0"
    assert {
        name: entry["feature_count"] for name, entry in manifest["models"].items()
    } == {
        "avg_resolution": 27,
        "rebuffering_ratio": 40,
        "startup_latency": 17,
        "bitrate_switches_per_second": 16,
    }

