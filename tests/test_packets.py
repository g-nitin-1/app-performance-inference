from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from netqoe.packets import PACKET_COLUMNS, PacketFormatError, load_packet_table, pcap_to_frame


def test_packet_csv_is_normalized(tmp_path: Path) -> None:
    path = tmp_path / "packets.csv"
    pd.DataFrame(
        [
            {"timestamp": 2, "tcpLen": None, "udpLen": 20, "payloadProtocolNumber": 17},
            {"timestamp": 1, "tcpLen": 10, "udpLen": None, "payloadProtocolNumber": 6},
        ]
    ).to_csv(path, index=False)

    frame = load_packet_table(path)

    assert tuple(frame.columns) == PACKET_COLUMNS
    assert frame["timestamp"].tolist() == [1, 2]
    assert frame["tcpLen"].tolist() == [10, 0]
    assert frame["udpLen"].tolist() == [0, 20]


def test_missing_packet_columns_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "invalid.csv"
    pd.DataFrame([{"timestamp": 1}]).to_csv(path, index=False)

    with pytest.raises(PacketFormatError):
        load_packet_table(path)


def test_pcap_retains_tcp_and_udp_payloads(tmp_path: Path) -> None:
    pytest.importorskip("scapy")
    from scapy.layers.inet import IP, TCP, UDP
    from scapy.layers.l2 import Ether
    from scapy.packet import Raw
    from scapy.utils import wrpcap

    path = tmp_path / "mixed.pcap"
    packets = [
        Ether() / IP() / TCP(sport=1000, dport=443) / Raw(b"tcp"),
        Ether() / IP() / UDP(sport=1001, dport=443) / Raw(b"quic"),
    ]
    packets[0].time = 1.0
    packets[1].time = 2.0
    wrpcap(str(path), packets)

    frame = pcap_to_frame(path)

    assert frame["tcpLen"].tolist() == [3, 0]
    assert frame["udpLen"].tolist() == [0, 4]
    assert frame["payloadProtocolNumber"].tolist() == [6, 17]

