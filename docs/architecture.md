# Architecture

## Components

### Measurement

The collectors create one directory per run containing:

- `capture.pcap`: packet capture for the selected interface.
- A workload-specific ground-truth CSV.
- `network_profile.csv`: the applied bandwidth and latency at each interval.
- `chrome_performance_log.json`: raw Chrome DevTools performance events.
- `manifest.json`: parameters, status, timestamp, and failure details.

`BidirectionalNetworkShaper` redirects ingress traffic to an IFB device and
applies the same `netem` profile to the physical interface and IFB device.
Cleanup runs through context managers even after browser or capture failures.

### Packet Normalization

`netqoe.packets` accepts PCAP, PCAPNG, or CSV and emits:

| Column | Meaning |
| --- | --- |
| `timestamp` | Packet timestamp in seconds |
| `tcpLen` | TCP payload bytes, otherwise zero |
| `udpLen` | UDP payload bytes, otherwise zero |
| `payloadProtocolNumber` | IP transport protocol number |

UDP is retained because modern encrypted applications frequently use QUIC.
The feature layer reads sizes and timing only.

### Feature Extraction

Features are divided into four ordered contracts:

- Resolution: 27 throughput, packet-size, and burst features.
- Rebuffering: 40 gap, throughput-drop, burst, and buffer-proxy features.
- Startup: 17 early-byte and threshold-time features.
- Switching: 16 multi-window variability and direction-change features.

Order is validated before inference because the persisted estimators were
trained from numeric arrays rather than named DataFrames.

### Inference

The packaged manifest records artifact hash, expected scikit-learn version,
feature count, target mapping, and dataset lineage. Loading fails when the
runtime version or artifact hash does not match. A version-mismatch override is
available only for investigation because scikit-learn does not support
cross-version pickle loading.

## Trust Boundaries

- Packet payload bytes are counted but never decoded or stored by the inference
  pipeline.
- PCAP files can still contain sensitive metadata and payloads; they remain
  excluded from Git.
- Python pickle can execute code. The bundled artifact is hash-pinned, and a
  custom artifact produces an explicit warning.

