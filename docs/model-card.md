# Model Card

## Purpose

Estimate four video QoE properties from packet timing and transport payload
lengths:

| Artifact key | Published output | Features |
| --- | --- | ---: |
| `avg_resolution` | `average_resolution_p` | 27 |
| `rebuffering_ratio` | `rebuffering_ratio` | 40 |
| `startup_latency` | `startup_latency_s` | 17 |
| `bitrate_switches_per_second` | `bitrate_switches_per_second` | 16 |

The estimators are histogram gradient-boosting regressors, with transformed
targets used for three outputs.

## Artifact Contract

- File: `src/netqoe/artifacts/qoe_models.pkl`
- SHA-256:
  `a64e241cf36b07d3fd9d6b841ae6c236f6f56e313f3d7ad50da480365a5619e9`
- Training scikit-learn version: `1.8.0`
- Dataset identifier: `benchmark-v2`

The CLI rejects a mismatched scikit-learn version by default. This is necessary
because pickle compatibility across scikit-learn versions is unsupported.

## Intended Use

- Demonstrating passive QoE inference techniques.
- Comparing predictions with player telemetry in controlled experiments.
- Network observability research where payload inspection is undesirable.

## Not Intended For

- Billing, SLA enforcement, or safety-critical decisions.
- Claims about individual user satisfaction.
- Use on traffic populations unlike the unavailable training distribution.

## Known Limitations

- Raw training data, split methodology, and evaluation metrics are unavailable.
- Feature proxies cannot perfectly reconstruct player state.
- Output is post-processed to enforce physical bounds.
- Model behavior under distribution shift has not been quantified.
- The artifact is Python pickle and must be treated as trusted executable data.

