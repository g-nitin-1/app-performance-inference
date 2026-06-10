from __future__ import annotations

import math
from pathlib import Path

from netqoe.features import FEATURE_NAMES, extract_feature_groups, extract_features

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sample_packets.csv"


def test_feature_groups_match_model_contract() -> None:
    groups = extract_feature_groups(SAMPLE)

    assert {name: len(values) for name, values in groups.items()} == {
        "resolution": 27,
        "rebuffering": 40,
        "startup": 17,
        "switches": 16,
    }
    for name, values in groups.items():
        assert tuple(values) == FEATURE_NAMES[name]
        assert all(math.isfinite(value) for value in values.values())


def test_combined_features_are_namespaced() -> None:
    values = extract_features(SAMPLE)

    assert len(values) == 100
    assert any(name.startswith("res_") for name in values)
    assert any(name.startswith("rebuf_") for name in values)
    assert any(name.startswith("start_") for name in values)
    assert any(name.startswith("switch_") for name in values)

