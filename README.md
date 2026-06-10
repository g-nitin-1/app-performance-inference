# NetQoE

NetQoE is a Linux/Python network observability project that estimates video
quality-of-experience metrics from transport metadata. It combines controlled
traffic measurement, PCAP normalization, feature engineering, and model
inference without inspecting application payload contents.

## What It Does

- Captures web, interactive AI, and DASH video traffic with `tcpdump`.
- Applies reproducible ingress and egress network conditions with `tc netem`
  and an IFB device.
- Normalizes TCP and UDP/QUIC packets to a small packet-table contract.
- Extracts 100 timing, throughput, burst, startup, and variability features.
- Predicts average resolution, rebuffering ratio, startup latency, and bitrate
  switch frequency.
- Records experiment manifests and per-second network profiles for auditability.

## Architecture

```text
Browser workloads                  Packet CSV benchmark
       |                                   |
       v                                   v
PCAP + measured QoE ------------> packet normalization
                                            |
                                            v
                                  ordered feature groups
                                            |
                                            v
                                  four QoE regressors
                                            |
                                            v
                                      JSON report
```

The measurement and inference components are one engineering system, but the
current model artifact and the locally collected traces have independent data
lineage. See [Data Lineage](docs/data-lineage.md) and
[Model Card](docs/model-card.md).

## Quick Start

The bundled models were serialized with Python-compatible scikit-learn `1.8.0`,
which requires Python 3.11 or newer.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

netqoe model-info
netqoe features examples/sample_packets.csv
netqoe predict examples/sample_packets.csv
```

Convert a capture to the portable packet schema:

```bash
netqoe packets capture.pcap --output packets.csv
netqoe predict capture.pcap --output prediction.json
```

Example prediction shape:

```json
{
  "packet_summary": {
    "duration_s": 9.8,
    "payload_packets": 20,
    "tcp_payload_bytes": 10900,
    "udp_payload_bytes": 8450
  },
  "predictions": {
    "average_resolution_p": 354.2,
    "bitrate_switches_per_second": 0.03,
    "rebuffering_ratio": 0.01,
    "startup_latency_s": 2.4
  }
}
```

Values above illustrate the output schema, not benchmark results.

## Controlled Collection

Collection requires Linux, Chrome, `tcpdump`, `tc`, IFB kernel support, and
`sudo` access. Install browser dependencies:

```bash
pip install -e ".[collection]"
python experiments/collect_video.py \
  --interface wlan0 \
  --experiments 5 \
  --duration 120
```

Equivalent collectors are provided for web browsing and interactive AI:

```bash
python experiments/collect_web.py --interface wlan0 --experiments 5
python experiments/collect_chatgpt.py --interface wlan0 --experiments 5
```

The interactive AI collector uses a persistent local browser profile and may
pause for manual authentication. Collect only traffic and account data you are
authorized to use.

## Repository Layout

```text
src/netqoe/        production packet, feature, inference, and system modules
experiments/       reproducible browser workload collectors
research/          offline flow-level exploratory analysis
configs/           workload URL and prompt inputs
docs/              architecture, data lineage, and model limitations
examples/          synthetic packet-table example
tests/             unit and integration tests
data/              local datasets, excluded from version control
```

## Development

```bash
pip install -e ".[dev,research,collection]"
pytest
ruff check src tests experiments research
```

## Current Limitations

- The bundled regressors are benchmark artifacts; the original training recipe
  and full evaluation dataset are not included.
- Predictions are estimates and must not be treated as direct player telemetry.
- Pickle artifacts must only be loaded from trusted sources.
- Browser DOM selectors and the hosted DASH reference player can change.
- The project does not decrypt TLS or inspect user content.

## License

MIT
