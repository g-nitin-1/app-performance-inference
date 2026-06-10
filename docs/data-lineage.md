# Data Lineage

NetQoE uses two distinct data sources. They are intentionally not represented
as one homogeneous dataset.

## `collected-v1`

Locally generated controlled-network experiments for:

- Web page loading.
- Interactive AI response latency.
- DASH video playback.

Each run contains packet capture, applied network conditions, a manifest, and
workload-specific measured QoE. The collectors in `experiments/` generate this
format under `data/collected-v1/`.

This dataset supports measurement-system validation and exploratory
flow-to-QoE analysis. It is not claimed as the training source for the bundled
models.

## `benchmark-v2`

A separate packet-table dataset used to develop the four bundled regressors.
Its expected packet schema is implemented by `netqoe.packets`, and its feature
contract is implemented by `netqoe.features`.

The complete raw benchmark and original training recipe are not present in this
repository. Consequently:

- The artifact can be demonstrated and inspected.
- Its feature dimensions and runtime dependencies can be validated.
- Reproducible retraining and independent accuracy claims cannot currently be
  made.

## Privacy

The production inference path uses timestamps, transport protocol, and payload
lengths. It does not parse TLS plaintext, URLs, prompts, responses, or media
content. Raw PCAPs and browser logs may contain sensitive information and are
excluded from version control.

