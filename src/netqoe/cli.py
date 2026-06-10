"""Command-line interface for packet conversion, features, and QoE inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from netqoe.features import extract_feature_groups
from netqoe.inference import ModelCompatibilityError, model_info, predict
from netqoe.packets import PacketFormatError, load_packet_table, write_packet_csv


def _write_json(value: Any, output: Path | None = None) -> None:
    text = json.dumps(value, indent=2, sort_keys=True)
    if output is None:
        print(text)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text + "\n", encoding="utf-8")
    print(output)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="netqoe",
        description="Infer application quality of experience from packet metadata.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    predict_parser = subparsers.add_parser(
        "predict", help="Predict QoE from a PCAP, PCAPNG, or normalized packet CSV."
    )
    predict_parser.add_argument("input", type=Path)
    predict_parser.add_argument("--model", type=Path, help="Trusted custom model pickle.")
    predict_parser.add_argument("--output", type=Path, help="Write JSON to this path.")
    predict_parser.add_argument(
        "--allow-version-mismatch",
        action="store_true",
        help="Allow unsupported cross-version scikit-learn loading.",
    )

    packet_parser = subparsers.add_parser(
        "packets", help="Normalize a packet capture to the model packet CSV schema."
    )
    packet_parser.add_argument("input", type=Path)
    packet_parser.add_argument("--output", type=Path, required=True)

    feature_parser = subparsers.add_parser(
        "features", help="Export the four ordered model feature groups."
    )
    feature_parser.add_argument("input", type=Path)
    feature_parser.add_argument("--output", type=Path)

    subparsers.add_parser("model-info", help="Show model provenance and compatibility.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "predict":
            result = predict(
                args.input,
                model_path=args.model,
                allow_version_mismatch=args.allow_version_mismatch,
            )
            _write_json(result, args.output)
        elif args.command == "packets":
            print(write_packet_csv(args.input, args.output))
        elif args.command == "features":
            packets = load_packet_table(args.input)
            _write_json(extract_feature_groups(packets), args.output)
        elif args.command == "model-info":
            _write_json(model_info())
        else:  # pragma: no cover - argparse enforces the choices
            parser.error(f"Unknown command: {args.command}")
    except (
        FileNotFoundError,
        ModelCompatibilityError,
        PacketFormatError,
        RuntimeError,
        ValueError,
    ) as exc:
        print(f"netqoe: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

