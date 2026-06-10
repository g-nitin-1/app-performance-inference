"""Model-compatible transport feature extraction."""

from __future__ import annotations

from collections.abc import Callable
from os import PathLike

import numpy as np
import pandas as pd

from netqoe.packets import load_packet_table

PacketSource = str | PathLike[str] | pd.DataFrame

RESOLUTION_FEATURES = (
    "total_bytes",
    "duration",
    "mean_bps",
    "pkt_count",
    "mean_pkt",
    "p90_pkt",
    "max_pkt",
    "large_pkt_ratio",
    "tcp_ratio",
    "udp_ratio",
    "median_bps",
    "p90_bps",
    "p10_bps",
    "std_bps",
    "bps_cv",
    "sustained_mean",
    "sustained_min",
    "bot10_bps",
    "burst_mean",
    "burst_p90",
    "burst_cv",
    "burst_rate",
    "burst_count",
    "bursts_ps",
    "early_late_ratio",
    "early_bps",
    "late_bps",
)

BUFFER_FEATURES = (
    "buf_rebuf_events",
    "buf_rebuf_ratio",
    "buf_min",
    "buf_mean",
    "buf_dl_mean",
    "buf_dl_std",
    "buf_dl_cv",
    "buf_tput_mean",
    "buf_tput_std",
)

REBUFFERING_FEATURES = (
    "n_gaps_05s",
    "n_gaps_1s",
    "n_gaps_2s",
    "max_gap",
    "mean_gap",
    "p90_gap",
    "p99_gap",
    "total_gap_time",
    "gap_fraction",
    "duration",
    "pkt_rate",
    "tput_cv",
    "tput_p10",
    "tput_std",
    "tput_min",
    "low_tput_frac",
    "zero_tput_frac",
    "longest_low_streak",
    "tput_drop_count",
    "burst_gap_mean",
    "burst_gap_p90",
    "bursts_ps",
    *BUFFER_FEATURES,
    *(f"{name}_2s" for name in BUFFER_FEATURES),
)

STARTUP_FEATURES = (
    "b_0.5s",
    "b_1s",
    "b_2s",
    "b_5s",
    "b_10s",
    "t_50kb",
    "t_100kb",
    "t_500kb",
    "t_1mb",
    "init_gap",
    "first_bps",
    "early_bps",
    "early_pkt_rate",
    "early_gap",
    "early_large_ratio",
    "early_tput_mean",
    "early_tput_p90",
)

SWITCH_FEATURES = (
    "duration",
    "pkt_count",
    "cv_1s",
    "cv_2s",
    "cv_5s",
    "std_1s",
    "dir_changes",
    "range_ratio",
    "iqr",
    "n_sig_changes",
    "mean_abs_change",
    "slope",
    "autocorr",
    "burst_cv",
    "burst_rate_std",
    "bursts_ps",
)

FEATURE_NAMES = {
    "resolution": RESOLUTION_FEATURES,
    "rebuffering": REBUFFERING_FEATURES,
    "startup": STARTUP_FEATURES,
    "switches": SWITCH_FEATURES,
}


def _load(source: PacketSource) -> pd.DataFrame:
    frame = load_packet_table(source)
    frame["payload_len"] = frame["tcpLen"] + frame["udpLen"]
    frame = frame[frame["payload_len"] > 0].reset_index(drop=True)
    if not frame.empty:
        frame["gap"] = frame["timestamp"].diff().fillna(0.0)
    return frame


def _throughput(frame: pd.DataFrame, window: float = 1.0) -> np.ndarray:
    if frame.empty:
        return np.array([0.0])
    timestamps = frame["timestamp"].to_numpy()
    sizes = frame["payload_len"].to_numpy()
    indices = np.floor((timestamps - timestamps[0]) / window).astype(int)
    return np.bincount(indices, weights=sizes, minlength=int(indices.max()) + 1) / window


def _bursts(
    frame: pd.DataFrame, gap_threshold: float = 0.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if frame.empty:
        return (
            np.array([0.0]),
            np.array([1e-6]),
            np.array([0.0]),
            np.array([0.0]),
        )
    gaps = frame["gap"].to_numpy()
    sizes = frame["payload_len"].to_numpy()
    timestamps = frame["timestamp"].to_numpy()
    starts = np.concatenate(([0], np.where(gaps > gap_threshold)[0]))
    ends = np.concatenate((starts[1:] - 1, [len(frame) - 1]))
    burst_sizes = np.array(
        [
            sizes[start : end + 1].sum()
            for start, end in zip(starts, ends, strict=True)
        ]
    )
    durations = np.array(
        [
            max(timestamps[end] - timestamps[start], 1e-6)
            for start, end in zip(starts, ends, strict=True)
        ]
    )
    inter_gaps = gaps[starts[1:]] if len(starts) > 1 else np.array([0.0])
    return burst_sizes, durations, burst_sizes / durations, inter_gaps


def _longest_streak(mask: np.ndarray) -> float:
    best = current = 0
    for value in mask:
        current = current + 1 if value else 0
        best = max(best, current)
    return float(best)


def _simulate_buffer(
    burst_sizes: np.ndarray,
    burst_durations: np.ndarray,
    inter_gaps: np.ndarray,
    segment_length: float = 5.0,
) -> dict[str, float]:
    if len(burst_sizes) < 2:
        return dict.fromkeys(BUFFER_FEATURES, 0.0)

    throughputs = burst_sizes / np.maximum(burst_durations, 1e-6)
    buffer = rebuffer_events = rebuffer_time = total_time = 0.0
    levels = []

    # This ordering is retained as part of the feature contract used to train benchmark-v2.
    for index in range(len(burst_sizes)):
        gap = inter_gaps[index] if index < len(inter_gaps) else 0.0
        elapsed = burst_durations[index] + gap
        total_time += elapsed
        buffer += segment_length
        deficit = max(0.0, elapsed - buffer)
        if deficit > 0:
            rebuffer_events += 1
            rebuffer_time += deficit
        buffer = max(0.0, buffer - elapsed)
        levels.append(buffer)

    level_array = np.asarray(levels)
    mean_download = float(burst_durations.mean())
    return {
        "buf_rebuf_events": float(rebuffer_events),
        "buf_rebuf_ratio": float(rebuffer_time / max(total_time, 1e-3)),
        "buf_min": float(level_array.min()),
        "buf_mean": float(level_array.mean()),
        "buf_dl_mean": mean_download,
        "buf_dl_std": float(burst_durations.std()),
        "buf_dl_cv": float(burst_durations.std() / mean_download)
        if mean_download > 0
        else 0.0,
        "buf_tput_mean": float(throughputs.mean()),
        "buf_tput_std": float(throughputs.std()),
    }


def extract_resolution(source: PacketSource) -> dict[str, float]:
    frame = _load(source)
    if frame.empty:
        return dict.fromkeys(RESOLUTION_FEATURES, 0.0)

    total_bytes = float(frame["payload_len"].sum())
    duration = max(float(frame["timestamp"].iloc[-1] - frame["timestamp"].iloc[0]), 1e-3)
    sizes = frame["payload_len"].to_numpy()
    denominator = total_bytes if total_bytes > 0 else 1.0
    throughput = _throughput(frame)
    mean_throughput = float(throughput.mean())
    sustained = throughput[throughput >= np.median(throughput)]
    bottom = throughput[throughput <= np.percentile(throughput, 10)]
    burst_sizes, _, burst_rates, _ = _bursts(frame)
    mean_burst = float(burst_sizes.mean())
    start, end = frame["timestamp"].iloc[[0, -1]]
    early_cutoff = start + 0.3 * (end - start)
    late_cutoff = start + 0.7 * (end - start)
    early_bps = float(frame.loc[frame["timestamp"] <= early_cutoff, "payload_len"].sum()) / max(
        early_cutoff - start, 1e-3
    )
    late_bps = float(frame.loc[frame["timestamp"] >= late_cutoff, "payload_len"].sum()) / max(
        end - late_cutoff, 1e-3
    )

    return {
        "total_bytes": total_bytes,
        "duration": duration,
        "mean_bps": total_bytes / duration,
        "pkt_count": float(len(frame)),
        "mean_pkt": float(sizes.mean()),
        "p90_pkt": float(np.percentile(sizes, 90)),
        "max_pkt": float(sizes.max()),
        "large_pkt_ratio": float((sizes > 1000).mean()),
        "tcp_ratio": float(frame["tcpLen"].sum() / denominator),
        "udp_ratio": float(frame["udpLen"].sum() / denominator),
        "median_bps": float(np.median(throughput)),
        "p90_bps": float(np.percentile(throughput, 90)),
        "p10_bps": float(np.percentile(throughput, 10)),
        "std_bps": float(throughput.std()),
        "bps_cv": float(throughput.std() / mean_throughput)
        if mean_throughput > 0
        else 0.0,
        "sustained_mean": float(sustained.mean()) if len(sustained) else 0.0,
        "sustained_min": float(sustained.min()) if len(sustained) else 0.0,
        "bot10_bps": float(bottom.mean()) if len(bottom) else 0.0,
        "burst_mean": mean_burst,
        "burst_p90": float(np.percentile(burst_sizes, 90)),
        "burst_cv": float(burst_sizes.std() / mean_burst) if mean_burst > 0 else 0.0,
        "burst_rate": float(burst_rates.mean()),
        "burst_count": float(len(burst_sizes)),
        "bursts_ps": float(len(burst_sizes) / duration),
        "early_late_ratio": float(early_bps / late_bps) if late_bps > 0 else 1.0,
        "early_bps": early_bps,
        "late_bps": late_bps,
    }


def extract_rebuffering(source: PacketSource) -> dict[str, float]:
    frame = _load(source)
    if frame.empty:
        return dict.fromkeys(REBUFFERING_FEATURES, 0.0)

    duration = max(float(frame["timestamp"].iloc[-1] - frame["timestamp"].iloc[0]), 1e-3)
    gaps = frame["gap"].to_numpy()[1:]
    total_gap_time = float(gaps[gaps > 0.5].sum()) if len(gaps) else 0.0
    throughput = _throughput(frame)
    mean_throughput = float(throughput.mean())
    low_mask = throughput < (0.2 * mean_throughput if mean_throughput > 0 else 0)
    burst_sizes, burst_durations, _, inter_gaps = _bursts(frame)

    features = {
        "n_gaps_05s": float((gaps > 0.5).sum()),
        "n_gaps_1s": float((gaps > 1.0).sum()),
        "n_gaps_2s": float((gaps > 2.0).sum()),
        "max_gap": float(gaps.max()) if len(gaps) else 0.0,
        "mean_gap": float(gaps.mean()) if len(gaps) else 0.0,
        "p90_gap": float(np.percentile(gaps, 90)) if len(gaps) else 0.0,
        "p99_gap": float(np.percentile(gaps, 99)) if len(gaps) else 0.0,
        "total_gap_time": total_gap_time,
        "gap_fraction": total_gap_time / duration,
        "duration": duration,
        "pkt_rate": float(len(frame) / duration),
        "tput_cv": float(throughput.std() / mean_throughput)
        if mean_throughput > 0
        else 0.0,
        "tput_p10": float(np.percentile(throughput, 10)),
        "tput_std": float(throughput.std()),
        "tput_min": float(throughput.min()),
        "low_tput_frac": float(low_mask.mean()),
        "zero_tput_frac": float((throughput == 0).mean()),
        "longest_low_streak": _longest_streak(low_mask),
        "tput_drop_count": float(
            (throughput[1:] / np.maximum(throughput[:-1], 1.0) < 0.5).sum()
        )
        if len(throughput) > 1
        else 0.0,
        "burst_gap_mean": float(inter_gaps.mean()),
        "burst_gap_p90": float(np.percentile(inter_gaps, 90)),
        "bursts_ps": float(len(burst_sizes) / duration),
    }

    for suffix, segment_length in (("", 5.0), ("_2s", 2.0)):
        for name, value in _simulate_buffer(
            burst_sizes, burst_durations, inter_gaps, segment_length
        ).items():
            features[f"{name}{suffix}"] = value
    return features


def extract_startup(source: PacketSource) -> dict[str, float]:
    frame = _load(source)
    if frame.empty:
        return dict.fromkeys(STARTUP_FEATURES, 0.0)

    timestamp_zero = frame["timestamp"].iloc[0]
    times = frame["timestamp"].to_numpy() - timestamp_zero
    sizes = frame["payload_len"].to_numpy()
    cumulative_sizes = np.cumsum(sizes)
    features = {
        f"b_{seconds}s": float(sizes[times <= seconds].sum())
        for seconds in (0.5, 1, 2, 5, 10)
    }
    for threshold, label in (
        (50_000, "50kb"),
        (100_000, "100kb"),
        (500_000, "500kb"),
        (1_000_000, "1mb"),
    ):
        index = int(np.searchsorted(cumulative_sizes, threshold))
        features[f"t_{label}"] = float(times[index]) if index < len(times) else float(times[-1])

    features["init_gap"] = float(frame["gap"].iloc[1]) if len(frame) > 1 else 0.0
    features["first_bps"] = features["b_1s"]
    early_mask = times <= 5
    early = frame[early_mask]
    if len(early) > 1:
        early_duration = max(float(times[early_mask][-1]), 1e-3)
        early_throughput = _throughput(early)
        features.update(
            {
                "early_bps": float(early["payload_len"].sum() / early_duration),
                "early_pkt_rate": float(len(early) / early_duration),
                "early_gap": float(early["gap"].mean()),
                "early_large_ratio": float((early["payload_len"].to_numpy() > 1000).mean()),
                "early_tput_mean": float(early_throughput.mean()),
                "early_tput_p90": float(np.percentile(early_throughput, 90)),
            }
        )
    else:
        features.update(
            {
                "early_bps": 0.0,
                "early_pkt_rate": 0.0,
                "early_gap": 0.0,
                "early_large_ratio": 0.0,
                "early_tput_mean": 0.0,
                "early_tput_p90": 0.0,
            }
        )
    return features


def extract_switches(source: PacketSource) -> dict[str, float]:
    frame = _load(source)
    if frame.empty:
        return dict.fromkeys(SWITCH_FEATURES, 0.0)

    duration = max(float(frame["timestamp"].iloc[-1] - frame["timestamp"].iloc[0]), 1e-3)
    throughput_1s = _throughput(frame, 1.0)
    features = {"duration": duration, "pkt_count": float(len(frame))}
    for window, label in ((1.0, "1s"), (2.0, "2s"), (5.0, "5s")):
        throughput = _throughput(frame, window)
        mean = float(throughput.mean())
        features[f"cv_{label}"] = float(throughput.std() / mean) if mean > 0 else 0.0

    features["std_1s"] = float(throughput_1s.std())
    if len(throughput_1s) > 2:
        signs = np.sign(np.diff(throughput_1s))
        signs = signs[signs != 0]
        features["dir_changes"] = (
            float((np.diff(signs) != 0).sum()) if len(signs) > 1 else 0.0
        )
    else:
        features["dir_changes"] = 0.0

    features["range_ratio"] = float(throughput_1s.max() / max(throughput_1s.min(), 1.0))
    features["iqr"] = float(
        np.percentile(throughput_1s, 75) - np.percentile(throughput_1s, 25)
    )
    if len(throughput_1s) > 1:
        absolute_changes = np.abs(np.diff(throughput_1s)) / np.maximum(
            throughput_1s[:-1], 1.0
        )
        features["n_sig_changes"] = float((absolute_changes > 0.3).sum())
        features["mean_abs_change"] = float(absolute_changes.mean())
    else:
        features["n_sig_changes"] = 0.0
        features["mean_abs_change"] = 0.0

    x = np.arange(len(throughput_1s))
    x_mean = x.mean()
    y_mean = throughput_1s.mean()
    variance = ((x - x_mean) ** 2).sum()
    features["slope"] = (
        float(((x - x_mean) * (throughput_1s - y_mean)).sum() / variance)
        if variance > 0
        else 0.0
    )
    previous, current = throughput_1s[:-1], throughput_1s[1:]
    features["autocorr"] = (
        float(np.corrcoef(previous, current)[0, 1])
        if len(previous) > 1 and previous.std() > 0 and current.std() > 0
        else 0.0
    )
    burst_sizes, _, burst_rates, _ = _bursts(frame)
    mean_burst = float(burst_sizes.mean())
    features["burst_cv"] = (
        float(burst_sizes.std() / mean_burst) if mean_burst > 0 else 0.0
    )
    features["burst_rate_std"] = float(burst_rates.std())
    features["bursts_ps"] = float(len(burst_sizes) / duration)
    return features


EXTRACTORS: dict[str, Callable[[PacketSource], dict[str, float]]] = {
    "resolution": extract_resolution,
    "rebuffering": extract_rebuffering,
    "startup": extract_startup,
    "switches": extract_switches,
}


def extract_feature_groups(source: PacketSource) -> dict[str, dict[str, float]]:
    """Extract all four ordered model input groups from one packet source."""
    frame = load_packet_table(source)
    groups = {name: extractor(frame) for name, extractor in EXTRACTORS.items()}
    for name, values in groups.items():
        expected = FEATURE_NAMES[name]
        if tuple(values) != expected:
            raise RuntimeError(f"Feature order mismatch for {name}")
    return groups


def extract_features(source: PacketSource) -> dict[str, float]:
    """Return one namespaced feature dictionary for inspection or export."""
    prefixes = {
        "resolution": "res",
        "rebuffering": "rebuf",
        "startup": "start",
        "switches": "switch",
    }
    return {
        f"{prefixes[group]}_{name}": value
        for group, values in extract_feature_groups(source).items()
        for name, value in values.items()
    }
