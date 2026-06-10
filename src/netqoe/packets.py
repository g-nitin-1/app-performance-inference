"""Packet-table loading and PCAP normalization."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from os import PathLike

PACKET_COLUMNS = ("timestamp", "tcpLen", "udpLen", "payloadProtocolNumber")
PCAP_SUFFIXES = {".pcap", ".pcapng", ".cap"}


class PacketFormatError(ValueError):
    """Raised when an input cannot be normalized to the packet contract."""


def load_packet_table(source: str | PathLike[str] | pd.DataFrame) -> pd.DataFrame:
    """Load a packet CSV or PCAP into the model's four-column packet schema."""
    if isinstance(source, pd.DataFrame):
        frame = source.copy()
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(path)
        if path.suffix.lower() in PCAP_SUFFIXES:
            frame = pcap_to_frame(path)
        elif path.suffix.lower() == ".csv":
            frame = pd.read_csv(path)
        else:
            raise PacketFormatError(
                f"Unsupported input {path}. Expected CSV, PCAP, or PCAPNG."
            )

    missing = [column for column in PACKET_COLUMNS if column not in frame.columns]
    if missing:
        raise PacketFormatError(f"Packet table is missing required columns: {missing}")

    frame = frame.loc[:, PACKET_COLUMNS].copy()
    for column in PACKET_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame.dropna(subset=["timestamp"])
    frame["tcpLen"] = frame["tcpLen"].fillna(0.0).clip(lower=0.0)
    frame["udpLen"] = frame["udpLen"].fillna(0.0).clip(lower=0.0)
    frame["payloadProtocolNumber"] = frame["payloadProtocolNumber"].fillna(0).astype(int)
    return frame.sort_values("timestamp").reset_index(drop=True)


def pcap_to_frame(path: str | PathLike[str]) -> pd.DataFrame:
    """Extract transport payload lengths from TCP, UDP, and QUIC-capable UDP packets."""
    try:
        from scapy.layers.inet import IP, TCP, UDP
        from scapy.layers.inet6 import IPv6
        from scapy.utils import PcapReader
    except ImportError as exc:
        raise RuntimeError(
            "PCAP support requires Scapy. Install the project with `pip install -e .`."
        ) from exc

    rows: list[dict[str, float | int]] = []
    try:
        with PcapReader(str(path)) as packets:
            for packet in packets:
                if not (packet.haslayer(IP) or packet.haslayer(IPv6)):
                    continue

                timestamp = float(packet.time)
                if packet.haslayer(TCP):
                    rows.append(
                        {
                            "timestamp": timestamp,
                            "tcpLen": len(bytes(packet[TCP].payload)),
                            "udpLen": 0,
                            "payloadProtocolNumber": 6,
                        }
                    )
                elif packet.haslayer(UDP):
                    rows.append(
                        {
                            "timestamp": timestamp,
                            "tcpLen": 0,
                            "udpLen": len(bytes(packet[UDP].payload)),
                            "payloadProtocolNumber": 17,
                        }
                    )
    except (OSError, ValueError) as exc:
        raise PacketFormatError(f"Could not parse packet capture {path}: {exc}") from exc

    return pd.DataFrame(rows, columns=PACKET_COLUMNS)


def write_packet_csv(source: str | PathLike[str], output: str | PathLike[str]) -> Path:
    """Convert an input packet capture to the normalized CSV representation."""
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    load_packet_table(source).to_csv(output_path, index=False)
    return output_path

