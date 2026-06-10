"""QoE model loading, compatibility validation, and prediction."""

from __future__ import annotations

import hashlib
import json
import pickle
import warnings
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import sklearn

from netqoe import artifacts
from netqoe.features import FEATURE_NAMES, extract_feature_groups
from netqoe.packets import load_packet_table


class ModelCompatibilityError(RuntimeError):
    """Raised when a model artifact cannot be used under the declared contract."""


@dataclass(frozen=True)
class PredictionSpec:
    feature_group: str
    output_name: str
    minimum: float | None = None
    maximum: float | None = None


PREDICTION_SPECS = {
    "avg_resolution": PredictionSpec("resolution", "average_resolution_p", minimum=0.0),
    "rebuffering_ratio": PredictionSpec(
        "rebuffering", "rebuffering_ratio", minimum=0.0, maximum=1.0
    ),
    "startup_latency": PredictionSpec("startup", "startup_latency_s", minimum=0.0),
    "bitrate_switches_per_second": PredictionSpec(
        "switches", "bitrate_switches_per_second", minimum=0.0
    ),
}


def load_manifest() -> dict[str, Any]:
    manifest = resources.files(artifacts).joinpath("model_manifest.json")
    return json.loads(manifest.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_sklearn_version(manifest: dict[str, Any], allow_mismatch: bool) -> None:
    expected = manifest["training_environment"]["scikit_learn"]
    actual = sklearn.__version__
    if actual == expected:
        return
    message = (
        f"The bundled models require scikit-learn {expected}; this environment has {actual}. "
        "Cross-version pickle loading is unsupported and can change predictions."
    )
    if not allow_mismatch:
        raise ModelCompatibilityError(f"{message} Reinstall the project dependencies.")
    warnings.warn(message, RuntimeWarning, stacklevel=2)


def load_models(
    model_path: str | Path | None = None,
    *,
    allow_version_mismatch: bool = False,
) -> dict[str, Any]:
    """Load the trusted bundled model set after contract and integrity checks."""
    manifest = load_manifest()
    _validate_sklearn_version(manifest, allow_version_mismatch)

    if model_path is None:
        model_resource = resources.files(artifacts).joinpath(manifest["artifact"])
        with resources.as_file(model_resource) as packaged_path:
            path = Path(packaged_path)
            actual_hash = _sha256(path)
            if actual_hash != manifest["artifact_sha256"]:
                raise ModelCompatibilityError("Bundled model artifact failed its SHA-256 check.")
            with path.open("rb") as handle:
                models = pickle.load(handle)  # noqa: S301 - trusted, hash-pinned package artifact
    else:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(path)
        warnings.warn(
            "Loading a custom pickle can execute arbitrary code. Only use a trusted artifact.",
            RuntimeWarning,
            stacklevel=2,
        )
        with path.open("rb") as handle:
            models = pickle.load(handle)  # noqa: S301 - caller explicitly supplied trusted artifact

    if not isinstance(models, dict):
        raise ModelCompatibilityError("Model artifact must contain a dictionary.")
    if set(models) != set(PREDICTION_SPECS):
        raise ModelCompatibilityError(
            f"Unexpected model keys: {sorted(models)}; expected {sorted(PREDICTION_SPECS)}"
        )

    for name, spec in PREDICTION_SPECS.items():
        expected_count = len(FEATURE_NAMES[spec.feature_group])
        actual_count = getattr(models[name], "n_features_in_", None)
        if actual_count != expected_count:
            raise ModelCompatibilityError(
                f"{name} expects {actual_count} features; contract defines {expected_count}."
            )
    return models


def _bounded(value: float, spec: PredictionSpec) -> float:
    if not np.isfinite(value):
        raise ModelCompatibilityError(f"Model returned a non-finite value for {spec.output_name}.")
    if spec.minimum is not None:
        value = max(spec.minimum, value)
    if spec.maximum is not None:
        value = min(spec.maximum, value)
    return value


def predict(
    source: str | Path,
    *,
    model_path: str | Path | None = None,
    allow_version_mismatch: bool = False,
) -> dict[str, Any]:
    """Predict four video QoE metrics from a packet capture or packet CSV."""
    packets = load_packet_table(source)
    payload_bytes = packets["tcpLen"] + packets["udpLen"]
    active_packets = packets[payload_bytes > 0]
    if active_packets.empty:
        raise ValueError("The input contains no TCP or UDP payload packets.")

    groups = extract_feature_groups(packets)
    models = load_models(model_path, allow_version_mismatch=allow_version_mismatch)
    predictions: dict[str, float] = {}

    for model_name, spec in PREDICTION_SPECS.items():
        values = groups[spec.feature_group]
        matrix = np.asarray([[values[name] for name in FEATURE_NAMES[spec.feature_group]]])
        raw_value = float(models[model_name].predict(matrix)[0])
        predictions[spec.output_name] = _bounded(raw_value, spec)

    duration = float(active_packets["timestamp"].iloc[-1] - active_packets["timestamp"].iloc[0])
    return {
        "source": str(source),
        "packet_summary": {
            "payload_packets": int(len(active_packets)),
            "tcp_payload_bytes": int(active_packets["tcpLen"].sum()),
            "udp_payload_bytes": int(active_packets["udpLen"].sum()),
            "duration_s": max(duration, 0.0),
        },
        "predictions": predictions,
        "model_dataset": "benchmark-v2",
    }


def model_info() -> dict[str, Any]:
    """Return publishable model metadata without unpickling the artifact."""
    manifest = load_manifest()
    return {
        **manifest,
        "runtime_scikit_learn": sklearn.__version__,
        "runtime_compatible": (
            sklearn.__version__ == manifest["training_environment"]["scikit_learn"]
        ),
    }

