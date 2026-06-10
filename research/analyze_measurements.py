#!/usr/bin/env python3
import csv
import math
import os
import random
import time
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


def _load_scapy():
    try:
        from scapy.layers.inet import IP, TCP, UDP  # type: ignore
        from scapy.layers.inet6 import IPv6  # type: ignore
        from scapy.layers.l2 import Ether  # type: ignore
        from scapy.utils import PcapNgReader, RawPcapReader  # type: ignore
    except Exception as exc:
        raise SystemExit("scapy not available. Install with: pip install -e .[research]") from exc
    return IP, TCP, UDP, IPv6, Ether, RawPcapReader, PcapNgReader


IP, TCP, UDP, IPv6, Ether, RawPcapReader, PcapNgReader = _load_scapy()
random.seed(42)

MAX_PACKET_VECTORS_PER_EXPERIMENT = int(os.getenv("MAX_PACKET_VECTORS", "5000"))
FULL_PACKET_VECTORS = MAX_PACKET_VECTORS_PER_EXPERIMENT <= 0


def now_ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Logger:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._path = path
        self._fh = open(path, "w", encoding="utf-8")

    def write(self, msg: str):
        line = f"[{now_ts()}] {msg}"
        self._fh.write(line + "\n")
        self._fh.flush()
        print(line)

    def close(self):
        self._fh.close()


def ip_total_len(ip, raw_buf_len: int) -> int:
    if isinstance(ip, IP):
        return int(ip.len) if getattr(ip, "len", None) else int(len(ip))
    if isinstance(ip, IPv6):
        if getattr(ip, "plen", None) is not None:
            return int(ip.plen) + 40
        return int(len(ip))
    return int(raw_buf_len)


def update_welford(count, mean, m2, x):
    count += 1
    delta = x - mean
    mean += delta / count
    delta2 = x - mean
    m2 += delta2 * delta
    return count, mean, m2


def quantiles(vals, qs):
    if not vals:
        return {q: 0.0 for q in qs}
    arr = np.asarray(vals, dtype=float)
    return {q: float(np.percentile(arr, q)) for q in qs}


def bh_qvalues(pvals):
    pvals = np.asarray(pvals, dtype=float)
    n = int(pvals.size)
    if n == 0:
        return pvals
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def tcp_payload_len(tcp) -> int:
    try:
        return len(bytes(tcp.payload))
    except Exception:
        try:
            return len(tcp.payload)
        except Exception:
            return 0


def is_control_only_tcp(tcp) -> bool:
    # Deep Packet filtering: drop TCP segments with SYN/ACK/FIN and no payload.
    payload_len = tcp_payload_len(tcp)
    if payload_len > 0:
        return False
    try:
        flags = int(tcp.flags)
    except Exception:
        return False
    syn = 0x02
    fin = 0x01
    ack = 0x10
    return (flags & (syn | fin | ack)) != 0


def is_dns_transport(transport) -> bool:
    try:
        return int(transport.sport) == 53 or int(transport.dport) == 53
    except Exception:
        return False


def packet_vector_from_ip(ip) -> bytes:
    # Deep Packet style: remove Ethernet header, keep IP header + first 1480 bytes of IP payload => 1500 bytes.
    raw = bytes(ip)
    if len(raw) >= 1500:
        return raw[:1500]
    return raw + b"\x00" * (1500 - len(raw))


def reservoir_add(sample, seen_count, item, k):
    seen_count += 1
    if k <= 0:
        return sample, seen_count
    if len(sample) < k:
        sample.append(item)
    else:
        j = random.randint(1, seen_count)
        if j <= k:
            sample[j - 1] = item
    return sample, seen_count


def _meta_ts(meta):
    if hasattr(meta, "sec") and hasattr(meta, "usec"):
        return meta.sec + meta.usec / 1_000_000
    if hasattr(meta, "ts_sec") and hasattr(meta, "ts_usec"):
        return meta.ts_sec + meta.ts_usec / 1_000_000
    return 0.0


def iter_pcap_packets(path):
    with open(path, "rb") as fh:
        magic = fh.read(4)
        fh.seek(0)
        if magic == b"\x0a\x0d\x0d\x0a":
            reader = PcapNgReader(fh)
            try:
                for pkt in reader:
                    ts = float(getattr(pkt, "time", 0.0))
                    yield ts, bytes(pkt)
            finally:
                reader.close()
        else:
            reader = RawPcapReader(fh)
            try:
                for buf, meta in reader:
                    ts = _meta_ts(meta)
                    yield ts, buf
            finally:
                reader.close()


def process_pcap(path, capture_vectors=False, max_vectors=0, vector_sink=None):
    flows = {}
    total_packets = 0
    vector_sample = []
    vector_seen = 0
    for ts, buf in iter_pcap_packets(path):
        total_packets += 1
        try:
            eth = Ether(buf)
        except Exception:
            continue
        if eth.haslayer(IP):
            ip = eth[IP]
        elif eth.haslayer(IPv6):
            ip = eth[IPv6]
        else:
            continue
        if ip.haslayer(TCP):
            transport = ip[TCP]
            protocol = "tcp"
            if is_control_only_tcp(transport):
                continue
        elif ip.haslayer(UDP):
            transport = ip[UDP]
            protocol = "udp"
        else:
            continue

        src_ip = str(ip.src)
        dst_ip = str(ip.dst)

        # Remove DNS and TCP control-only packets; retain UDP/QUIC payload traffic.
        if is_dns_transport(transport):
            continue

        if capture_vectors:
            try:
                vec = packet_vector_from_ip(ip)
                if vector_sink is not None:
                    vector_sink.write(vec)
                    vector_seen += 1
                else:
                    vector_sample, vector_seen = reservoir_add(
                        vector_sample, vector_seen, vec, max_vectors
                    )
            except Exception:
                pass

        src = (src_ip, int(transport.sport))
        dst = (dst_ip, int(transport.dport))
        if src <= dst:
            a, b = src, dst
        else:
            a, b = dst, src

        key = (a[0], a[1], b[0], b[1], protocol)
        size = ip_total_len(ip, len(buf))

        st = flows.get(key)
        if st is None:
            st = {
                "first_ts": ts,
                "last_ts": ts,
                "pkt_count": 0,
                "byte_sum": 0,
                "iat_count": 0,
                "iat_mean": 0.0,
                "iat_m2": 0.0,
                "size_count": 0,
                "size_mean": 0.0,
                "size_m2": 0.0,
                "size_list": [],
                "iat_list": [],
                # Directional stats (a->b = forward)
                "fwd_first_ts": ts,
                "fwd_last_ts": ts,
                "bwd_first_ts": ts,
                "bwd_last_ts": ts,
                "fwd_pkt_count": 0,
                "bwd_pkt_count": 0,
                "fwd_byte_sum": 0,
                "bwd_byte_sum": 0,
                "fwd_iat_count": 0,
                "fwd_iat_mean": 0.0,
                "fwd_iat_m2": 0.0,
                "bwd_iat_count": 0,
                "bwd_iat_mean": 0.0,
                "bwd_iat_m2": 0.0,
                "fwd_size_count": 0,
                "fwd_size_mean": 0.0,
                "fwd_size_m2": 0.0,
                "bwd_size_count": 0,
                "bwd_size_mean": 0.0,
                "bwd_size_m2": 0.0,
            }
            flows[key] = st
        else:
            iat = ts - st["last_ts"]
            if iat >= 0:
                st["iat_count"], st["iat_mean"], st["iat_m2"] = update_welford(
                    st["iat_count"], st["iat_mean"], st["iat_m2"], iat
                )
                st["iat_list"].append(iat)

        st["size_count"], st["size_mean"], st["size_m2"] = update_welford(
            st["size_count"], st["size_mean"], st["size_m2"], size
        )
        st["size_list"].append(size)
        st["pkt_count"] += 1
        st["byte_sum"] += size
        st["last_ts"] = ts

        # Directional updates
        is_fwd = (src[0], src[1]) == a and (dst[0], dst[1]) == b
        if is_fwd:
            st["fwd_pkt_count"] += 1
            st["fwd_byte_sum"] += size
            if st["fwd_pkt_count"] == 1:
                st["fwd_first_ts"] = ts
            else:
                fiat = ts - st["fwd_last_ts"]
                if fiat >= 0:
                    st["fwd_iat_count"], st["fwd_iat_mean"], st["fwd_iat_m2"] = update_welford(
                        st["fwd_iat_count"], st["fwd_iat_mean"], st["fwd_iat_m2"], fiat
                    )
            st["fwd_size_count"], st["fwd_size_mean"], st["fwd_size_m2"] = update_welford(
                st["fwd_size_count"], st["fwd_size_mean"], st["fwd_size_m2"], size
            )
            st["fwd_last_ts"] = ts
        else:
            st["bwd_pkt_count"] += 1
            st["bwd_byte_sum"] += size
            if st["bwd_pkt_count"] == 1:
                st["bwd_first_ts"] = ts
            else:
                biat = ts - st["bwd_last_ts"]
                if biat >= 0:
                    st["bwd_iat_count"], st["bwd_iat_mean"], st["bwd_iat_m2"] = update_welford(
                        st["bwd_iat_count"], st["bwd_iat_mean"], st["bwd_iat_m2"], biat
                    )
            st["bwd_size_count"], st["bwd_size_mean"], st["bwd_size_m2"] = update_welford(
                st["bwd_size_count"], st["bwd_size_mean"], st["bwd_size_m2"], size
            )
            st["bwd_last_ts"] = ts

    return flows, total_packets, vector_sample, vector_seen


def finalize_flow(key, st):
    duration = st["last_ts"] - st["first_ts"] if st["pkt_count"] > 1 else 0.0
    if st["iat_count"] > 1:
        iat_std = math.sqrt(st["iat_m2"] / (st["iat_count"] - 1))
    else:
        iat_std = 0.0
    if st["size_count"] > 1:
        size_std = math.sqrt(st["size_m2"] / (st["size_count"] - 1))
    else:
        size_std = 0.0
    throughput_kbps = (st["byte_sum"] * 8 / 1000.0) / duration if duration > 0 else 0.0
    fwd_duration = st["fwd_last_ts"] - st["fwd_first_ts"] if st["fwd_pkt_count"] > 1 else 0.0
    bwd_duration = st["bwd_last_ts"] - st["bwd_first_ts"] if st["bwd_pkt_count"] > 1 else 0.0
    fwd_iat_std = math.sqrt(st["fwd_iat_m2"] / (st["fwd_iat_count"] - 1)) if st["fwd_iat_count"] > 1 else 0.0
    bwd_iat_std = math.sqrt(st["bwd_iat_m2"] / (st["bwd_iat_count"] - 1)) if st["bwd_iat_count"] > 1 else 0.0
    fwd_size_std = math.sqrt(st["fwd_size_m2"] / (st["fwd_size_count"] - 1)) if st["fwd_size_count"] > 1 else 0.0
    bwd_size_std = math.sqrt(st["bwd_size_m2"] / (st["bwd_size_count"] - 1)) if st["bwd_size_count"] > 1 else 0.0
    fwd_throughput_kbps = (st["fwd_byte_sum"] * 8 / 1000.0) / fwd_duration if fwd_duration > 0 else 0.0
    bwd_throughput_kbps = (st["bwd_byte_sum"] * 8 / 1000.0) / bwd_duration if bwd_duration > 0 else 0.0
    q_iat = quantiles(st["iat_list"], [50, 90, 99])
    q_size = quantiles(st["size_list"], [50, 90, 99])
    return {
        "flow_id": f"{key[0]}:{key[1]}-{key[2]}:{key[3]}",
        "protocol": key[4],
        "src_ip": key[0],
        "src_port": key[1],
        "dst_ip": key[2],
        "dst_port": key[3],
        "start_ts": float(st["first_ts"]),
        "end_ts": float(st["last_ts"]),
        "packets": st["pkt_count"],
        "bytes_total": st["byte_sum"],
        "duration_s": duration,
        "throughput_kbps": throughput_kbps,
        "mean_iat_ms": st["iat_mean"] * 1000.0 if st["iat_count"] else 0.0,
        "std_iat_ms": iat_std * 1000.0,
        "mean_pkt_size_bytes": st["size_mean"] if st["size_count"] else 0.0,
        "std_pkt_size_bytes": size_std,
        "iat_p50_ms": q_iat[50] * 1000.0,
        "iat_p90_ms": q_iat[90] * 1000.0,
        "iat_p99_ms": q_iat[99] * 1000.0,
        "pkt_size_p50_bytes": q_size[50],
        "pkt_size_p90_bytes": q_size[90],
        "pkt_size_p99_bytes": q_size[99],
        "fwd_packets": st["fwd_pkt_count"],
        "bwd_packets": st["bwd_pkt_count"],
        "fwd_bytes_total": st["fwd_byte_sum"],
        "bwd_bytes_total": st["bwd_byte_sum"],
        "fwd_duration_s": fwd_duration,
        "bwd_duration_s": bwd_duration,
        "fwd_throughput_kbps": fwd_throughput_kbps,
        "bwd_throughput_kbps": bwd_throughput_kbps,
        "fwd_mean_iat_ms": st["fwd_iat_mean"] * 1000.0 if st["fwd_iat_count"] else 0.0,
        "fwd_std_iat_ms": fwd_iat_std * 1000.0,
        "bwd_mean_iat_ms": st["bwd_iat_mean"] * 1000.0 if st["bwd_iat_count"] else 0.0,
        "bwd_std_iat_ms": bwd_iat_std * 1000.0,
        "fwd_mean_pkt_size_bytes": st["fwd_size_mean"] if st["fwd_size_count"] else 0.0,
        "fwd_std_pkt_size_bytes": fwd_size_std,
        "bwd_mean_pkt_size_bytes": st["bwd_size_mean"] if st["bwd_size_count"] else 0.0,
        "bwd_std_pkt_size_bytes": bwd_size_std,
    }


def compute_video_qoe(csv_path):
    df = pd.read_csv(csv_path)
    if df.empty:
        return {
            "average_resolution_p": np.nan,
            "rebuffering_ratio": np.nan,
            "startup_latency_s": np.nan,
            "playback_duration_s": np.nan,
        }
    df = df.sort_values("timestamp_ms")
    t = df["timestamp_ms"].to_numpy(dtype=float) / 1000.0
    b = df["buffer_level_s"].to_numpy(dtype=float)
    r = df["resolution_height_p"].to_numpy(dtype=float)

    if len(t) < 2:
        return {
            "average_resolution_p": float(r.mean()) if len(r) else np.nan,
            "rebuffering_ratio": 0.0,
            "startup_latency_s": 0.0,
            "playback_duration_s": 0.0,
        }

    dt = np.diff(t, append=t[-1])
    duration = float(t[-1] - t[0])
    if duration <= 0:
        duration = float(dt.sum())

    # Rebuffering when buffer is effectively empty.
    rebuffer = float(dt[b <= 0.1].sum())
    rebuffer_ratio = rebuffer / duration if duration > 0 else 0.0

    # Startup delay = time until buffer first becomes > 0.1s.
    startup_delay = 0.0
    idx = np.argmax(b > 0.1)
    if b.max() > 0.1:
        startup_delay = float(t[idx] - t[0])
    else:
        startup_delay = duration

    avg_res = float(np.average(r, weights=dt)) if dt.sum() > 0 else float(r.mean())

    return {
        "average_resolution_p": avg_res,
        "rebuffering_ratio": rebuffer_ratio,
        "startup_latency_s": startup_delay,
        "playback_duration_s": duration,
    }


def read_single_value(csv_path, column):
    df = pd.read_csv(csv_path)
    if df.empty:
        return np.nan
    return float(df[column].iloc[0])


def aggregate_experiment(flow_rows):
    if not flow_rows:
        return None
    df = pd.DataFrame(flow_rows)
    top = df.sort_values("bytes_total", ascending=False).iloc[0]
    agg = {
        "flow_count": int(df.shape[0]),
        "total_bytes": float(df["bytes_total"].sum()),
        "total_packets": float(df["packets"].sum()),
        "mean_flow_throughput_kbps": float(df["throughput_kbps"].mean()),
        "mean_flow_mean_iat_ms": float(df["mean_iat_ms"].mean()),
        "mean_flow_mean_pkt_size_bytes": float(df["mean_pkt_size_bytes"].mean()),
        "top_flow_throughput_kbps": float(top["throughput_kbps"]),
        "top_flow_mean_iat_ms": float(top["mean_iat_ms"]),
        "top_flow_std_iat_ms": float(top["std_iat_ms"]),
        "top_flow_mean_pkt_size_bytes": float(top["mean_pkt_size_bytes"]),
        "top_flow_std_pkt_size_bytes": float(top["std_pkt_size_bytes"]),
        "top_flow_duration_s": float(top["duration_s"]),
        "top_flow_bytes_total": float(top["bytes_total"]),
    }
    if "pair_flow_count" in df.columns:
        agg.update(
            {
                "mean_pair_flow_count": float(df["pair_flow_count"].mean()),
                "mean_pair_overlap_count": float(df["pair_overlap_count"].mean()),
                "mean_pair_overlap_ratio": float(df["pair_overlap_ratio"].mean()),
                "mean_pair_gap_prev_s": float(df["pair_gap_prev_s"].mean()),
                "mean_pair_gap_next_s": float(df["pair_gap_next_s"].mean()),
                "mean_pair_bytes_share": float(df["pair_bytes_share"].mean()),
            }
        )
    # Include directional/quantile summaries if present
    extra_cols = [
        "iat_p50_ms",
        "iat_p90_ms",
        "iat_p99_ms",
        "pkt_size_p50_bytes",
        "pkt_size_p90_bytes",
        "pkt_size_p99_bytes",
        "fwd_packets",
        "bwd_packets",
        "fwd_bytes_total",
        "bwd_bytes_total",
        "fwd_duration_s",
        "bwd_duration_s",
        "fwd_throughput_kbps",
        "bwd_throughput_kbps",
        "fwd_mean_iat_ms",
        "fwd_std_iat_ms",
        "bwd_mean_iat_ms",
        "bwd_std_iat_ms",
        "fwd_mean_pkt_size_bytes",
        "fwd_std_pkt_size_bytes",
        "bwd_mean_pkt_size_bytes",
        "bwd_std_pkt_size_bytes",
    ]
    for col in extra_cols:
        if col in df.columns:
            agg[f"mean_{col}"] = float(df[col].mean())
    return agg


def add_multi_flow_features(flow_rows):
    if not flow_rows:
        return
    min_start = min(r["start_ts"] for r in flow_rows)
    for r in flow_rows:
        r["flow_start_s"] = r["start_ts"] - min_start
        r["flow_end_s"] = r["end_ts"] - min_start
        r.pop("start_ts", None)
        r.pop("end_ts", None)

    pairs = {}
    for idx, r in enumerate(flow_rows):
        key = (*sorted([r["src_ip"], r["dst_ip"]]), r["protocol"])
        pairs.setdefault(key, []).append(idx)

    for idxs in pairs.values():
        bytes_total = sum(flow_rows[i]["bytes_total"] for i in idxs)
        intervals = [
            (i, flow_rows[i]["flow_start_s"], flow_rows[i]["flow_end_s"]) for i in idxs
        ]
        # Overlap counts
        for i, s, e in intervals:
            overlap = 0
            for j, s2, e2 in intervals:
                if i == j:
                    continue
                if s <= e2 and s2 <= e:
                    overlap += 1
            flow_rows[i]["pair_overlap_count"] = overlap
            flow_rows[i]["pair_overlap_ratio"] = overlap / max(1, len(idxs) - 1)

        # Gaps (by start time)
        intervals_sorted = sorted(intervals, key=lambda x: x[1])
        for pos, (i, s, e) in enumerate(intervals_sorted):
            gap_prev = 0.0
            gap_next = 0.0
            if pos > 0:
                _, _, prev_e = intervals_sorted[pos - 1]
                gap_prev = max(0.0, s - prev_e)
            if pos < len(intervals_sorted) - 1:
                _, next_s, _ = intervals_sorted[pos + 1]
                gap_next = max(0.0, next_s - e)
            flow_rows[i]["pair_gap_prev_s"] = gap_prev
            flow_rows[i]["pair_gap_next_s"] = gap_next
            flow_rows[i]["pair_flow_count"] = len(idxs)
            flow_rows[i]["pair_bytes_total"] = bytes_total
            flow_rows[i]["pair_bytes_share"] = (
                flow_rows[i]["bytes_total"] / bytes_total if bytes_total > 0 else 0.0
            )


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_dir = os.path.join(root, "data", "collected-v1")
    out_dir = os.path.join(root, "artifacts", "analysis")
    os.makedirs(out_dir, exist_ok=True)
    log = Logger(os.path.join(out_dir, "analysis_log.txt"))

    log.write("Starting data analysis")
    log.write(f"Data dir: {data_dir}")
    log.write(f"Output dir: {out_dir}")
    log.write("Packet parser: scapy (RawPcapReader/PcapNgReader)")
    log.write(
        "Filtering: drop DNS and TCP control-only segments; retain TCP and UDP/QUIC payload traffic"
    )
    if FULL_PACKET_VECTORS:
        log.write("Packet vectors: Deep Packet style 1500-byte IP header+payload, full export (bin)")
    else:
        log.write(
            f"Packet vectors: Deep Packet style 1500-byte IP header+payload, reservoir sample max={MAX_PACKET_VECTORS_PER_EXPERIMENT} (npz)"
        )
    log.write("Multi-flow features: per IP-pair overlap count/ratio, inter-flow gaps, byte share")
    log.write("Directional features: forward/backward stats + IAT/size quantiles (p50/p90/p99)")

    apps = {
        "web": {
            "qoe_file": "page_load.csv",
            "qoe_col": "wall_time_ms",
        },
        "interactive-ai": {
            "qoe_file": "response_time.csv",
            "qoe_col": "response_time_ms",
        },
        "video": {
            "qoe_file": "player_metrics.csv",
            "qoe_col": None,
        },
    }

    flow_csv_path = os.path.join(out_dir, "flow_features.csv")
    vectors_dir = os.path.join(out_dir, "packet_vectors")
    vectors_index_path = os.path.join(out_dir, "packet_vectors_index.csv")
    flow_fields = [
        "app",
        "experiment_id",
        "flow_id",
        "protocol",
        "src_ip",
        "src_port",
        "dst_ip",
        "dst_port",
        "flow_start_s",
        "flow_end_s",
        "packets",
        "bytes_total",
        "duration_s",
        "throughput_kbps",
        "mean_iat_ms",
        "std_iat_ms",
        "mean_pkt_size_bytes",
        "std_pkt_size_bytes",
        "iat_p50_ms",
        "iat_p90_ms",
        "iat_p99_ms",
        "pkt_size_p50_bytes",
        "pkt_size_p90_bytes",
        "pkt_size_p99_bytes",
        "fwd_packets",
        "bwd_packets",
        "fwd_bytes_total",
        "bwd_bytes_total",
        "fwd_duration_s",
        "bwd_duration_s",
        "fwd_throughput_kbps",
        "bwd_throughput_kbps",
        "fwd_mean_iat_ms",
        "fwd_std_iat_ms",
        "bwd_mean_iat_ms",
        "bwd_std_iat_ms",
        "fwd_mean_pkt_size_bytes",
        "fwd_std_pkt_size_bytes",
        "bwd_mean_pkt_size_bytes",
        "bwd_std_pkt_size_bytes",
        "pair_flow_count",
        "pair_overlap_count",
        "pair_overlap_ratio",
        "pair_gap_prev_s",
        "pair_gap_next_s",
        "pair_bytes_total",
        "pair_bytes_share",
    ]

    exp_rows = []
    qoe_rows = []
    flow_counts = {}

    vectors_index_fh = open(vectors_index_path, "w", newline="", encoding="utf-8")
    vectors_writer = csv.DictWriter(
        vectors_index_fh,
        fieldnames=[
            "app",
            "experiment_id",
            "packet_count_eligible",
            "packet_count_sampled",
            "vector_len",
            "max_sample",
            "format",
            "path",
        ],
    )
    vectors_writer.writeheader()

    with open(flow_csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=flow_fields)
        writer.writeheader()

        for app, cfg in apps.items():
            app_dir = os.path.join(data_dir, app)
            if not os.path.isdir(app_dir):
                log.write(f"WARNING: missing app directory: {app_dir}")
                continue
            exp_dirs = sorted(
                d for d in os.listdir(app_dir) if d.startswith("experiment_")
            )
            log.write(f"{app}: {len(exp_dirs)} experiments found")
            app_flow_count = 0

            for exp_id in exp_dirs:
                exp_path = os.path.join(app_dir, exp_id)
                pcap_path = os.path.join(exp_path, "capture.pcap")
                if not os.path.exists(pcap_path):
                    log.write(f"WARNING: missing pcap for {app}/{exp_id}")
                    continue

                start = time.time()
                vector_sink = None
                vec_out_path = None
                if FULL_PACKET_VECTORS:
                    app_vec_dir = os.path.join(vectors_dir, app)
                    os.makedirs(app_vec_dir, exist_ok=True)
                    vec_out_path = os.path.join(app_vec_dir, f"{exp_id}.bin")
                    vector_sink = open(vec_out_path, "wb")

                flows, pkt_total, vec_sample, vec_seen = process_pcap(
                    pcap_path,
                    capture_vectors=(FULL_PACKET_VECTORS or MAX_PACKET_VECTORS_PER_EXPERIMENT > 0),
                    max_vectors=MAX_PACKET_VECTORS_PER_EXPERIMENT,
                    vector_sink=vector_sink,
                )
                if vector_sink is not None:
                    vector_sink.close()
                flow_rows = []
                for key, st in flows.items():
                    row = finalize_flow(key, st)
                    row.update({"app": app, "experiment_id": exp_id})
                    flow_rows.append(row)

                # Add multi-flow features per Roughan et al. (concurrent flows between same IP pair)
                add_multi_flow_features(flow_rows)
                for row in flow_rows:
                    writer.writerow(row)
                app_flow_count += len(flow_rows)
                agg = aggregate_experiment(flow_rows)
                if agg:
                    agg.update({"app": app, "experiment_id": exp_id})
                    exp_rows.append(agg)

                # QoE metrics
                qoe = {"app": app, "experiment_id": exp_id}
                qoe_file = os.path.join(exp_path, cfg["qoe_file"])
                if not os.path.exists(qoe_file):
                    log.write(f"WARNING: missing QoE file for {app}/{exp_id}")
                    continue
                if app == "video":
                    qoe.update(compute_video_qoe(qoe_file))
                else:
                    qoe[cfg["qoe_col"]] = read_single_value(
                        qoe_file, cfg["qoe_col"]
                    )
                qoe_rows.append(qoe)

                elapsed = time.time() - start
                log.write(
                    f"{app}/{exp_id}: packets={pkt_total}, flows={len(flow_rows)}, time={elapsed:.1f}s"
                )

                # Save packet vectors (Deep Packet style)
                if FULL_PACKET_VECTORS:
                    vectors_writer.writerow(
                        {
                            "app": app,
                            "experiment_id": exp_id,
                            "packet_count_eligible": int(vec_seen),
                            "packet_count_sampled": int(vec_seen),
                            "vector_len": 1500,
                            "max_sample": MAX_PACKET_VECTORS_PER_EXPERIMENT,
                            "format": "bin",
                            "path": vec_out_path,
                        }
                    )
                elif MAX_PACKET_VECTORS_PER_EXPERIMENT > 0:
                    app_vec_dir = os.path.join(vectors_dir, app)
                    os.makedirs(app_vec_dir, exist_ok=True)
                    out_path = os.path.join(app_vec_dir, f"{exp_id}.npz")
                    if vec_sample:
                        arr = np.stack(
                            [np.frombuffer(v, dtype=np.uint8) for v in vec_sample],
                            axis=0,
                        )
                    else:
                        arr = np.zeros((0, 1500), dtype=np.uint8)
                    np.savez_compressed(out_path, X=arr)
                    vectors_writer.writerow(
                        {
                            "app": app,
                            "experiment_id": exp_id,
                            "packet_count_eligible": int(vec_seen),
                            "packet_count_sampled": int(arr.shape[0]),
                            "vector_len": 1500,
                            "max_sample": MAX_PACKET_VECTORS_PER_EXPERIMENT,
                            "format": "npz",
                            "path": out_path,
                        }
                    )

            flow_counts[app] = app_flow_count
            log.write(f"{app}: total flows={app_flow_count}")

    vectors_index_fh.close()

    # Save experiment-level and QoE metrics
    exp_df = pd.DataFrame(exp_rows)
    qoe_df = pd.DataFrame(qoe_rows)
    exp_df.to_csv(os.path.join(out_dir, "experiment_features.csv"), index=False)
    qoe_df.to_csv(os.path.join(out_dir, "qoe_metrics.csv"), index=False)
    log.write("Wrote experiment_features.csv and qoe_metrics.csv")

    # Correlation analysis
    corr_rows = []
    if not exp_df.empty and not qoe_df.empty:
        for app in apps:
            df = exp_df[exp_df["app"] == app].merge(
                qoe_df[qoe_df["app"] == app],
                on=["app", "experiment_id"],
                how="inner",
            )
            if df.empty:
                continue

            if app == "video":
                qoe_cols = [
                    "average_resolution_p",
                    "rebuffering_ratio",
                    "startup_latency_s",
                ]
            elif app == "web":
                qoe_cols = ["wall_time_ms"]
            else:
                qoe_cols = ["response_time_ms"]

            feature_cols = [
                c
                for c in df.columns
                if c
                not in {
                    "app",
                    "experiment_id",
                    "wall_time_ms",
                    "response_time_ms",
                    "average_resolution_p",
                    "rebuffering_ratio",
                    "startup_latency_s",
                    "playback_duration_s",
                }
                and pd.api.types.is_numeric_dtype(df[c])
            ]

            for q in qoe_cols:
                if q not in df.columns:
                    continue
                for feature in feature_cols:
                    sub = df[[q, feature]].dropna()
                    if len(sub) < 3:
                        continue
                    try:
                        r, p = stats.pearsonr(
                            sub[q].to_numpy(), sub[feature].to_numpy()
                        )
                    except Exception:
                        continue
                    if not np.isfinite(r) or not np.isfinite(p):
                        continue
                    corr_rows.append(
                        {
                            "app": app,
                            "qoe_metric": q,
                            "feature": feature,
                            "pearson_r": float(r),
                            "p_value": float(p),
                            "n": int(len(sub)),
                        }
                    )

    corr_df = pd.DataFrame(corr_rows)
    if not corr_df.empty and "p_value" in corr_df.columns:
        corr_df["q_value"] = np.nan
        for (_, _), idx in corr_df.groupby(["app", "qoe_metric"]).groups.items():
            pvals = corr_df.loc[idx, "p_value"].to_numpy()
            corr_df.loc[idx, "q_value"] = bh_qvalues(pvals)
        corr_df["significant_0_05"] = corr_df["q_value"] <= 0.05
    corr_df.to_csv(os.path.join(out_dir, "correlation_summary.csv"), index=False)
    log.write("Wrote correlation_summary.csv (pearson_r, p_value, q_value, significant_0_05)")

    # PCA for separability on experiment-level features
    if len(exp_df) >= 2:
        pca_features = [
            c
            for c in exp_df.columns
            if c not in {"app", "experiment_id"} and pd.api.types.is_numeric_dtype(exp_df[c])
        ]
        X = exp_df[pca_features].fillna(0.0).to_numpy()
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        component_count = min(2, Xs.shape[0], Xs.shape[1])
        pca = PCA(n_components=component_count, random_state=42)
        Xp = pca.fit_transform(Xs)
        pca_df = exp_df[["app", "experiment_id"]].copy()
        pca_df["pc1"] = Xp[:, 0]
        pca_df["pc2"] = Xp[:, 1] if component_count > 1 else 0.0
        pca_df.to_csv(os.path.join(out_dir, "pca_experiments.csv"), index=False)
        log.write(
            "PCA explained variance ratio: "
            + ", ".join(f"{value:.3f}" for value in pca.explained_variance_ratio_)
        )

        # Centroid distances in PCA space
        centroids = pca_df.groupby("app")[["pc1", "pc2"]].mean()
        apps_list = list(centroids.index)
        for i in range(len(apps_list)):
            for j in range(i + 1, len(apps_list)):
                a, b = apps_list[i], apps_list[j]
                dist = float(np.linalg.norm(centroids.loc[a] - centroids.loc[b]))
                log.write(f"PCA centroid distance {a} vs {b}: {dist:.3f}")

        # t-SNE visualization (no modeling)
        n = Xs.shape[0]
        if n >= 3:
            perplexity = min(30, max(2, (n - 1) // 3), n - 1)
            tsne = TSNE(
                n_components=2,
                random_state=42,
                perplexity=perplexity,
                init="pca",
                learning_rate="auto",
            )
            Xts = tsne.fit_transform(Xs)
            tsne_df = exp_df[["app", "experiment_id"]].copy()
            tsne_df["tsne1"] = Xts[:, 0]
            tsne_df["tsne2"] = Xts[:, 1]
            tsne_df.to_csv(os.path.join(out_dir, "tsne_experiments.csv"), index=False)
            log.write(f"t-SNE params: perplexity={perplexity}, n={n}")

    # Summary for log
    log.write("Summary")
    for app, count in flow_counts.items():
        log.write(f"{app}: flows={count}")
    log.write("Done")
    log.close()


if __name__ == "__main__":
    main()
