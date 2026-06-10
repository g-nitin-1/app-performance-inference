"""Linux experiment primitives shared by the browser collectors."""

from __future__ import annotations

import csv
import json
import random
import re
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

INTERFACE_PATTERN = re.compile(r"^[A-Za-z0-9_.:-]+$")


def _validate_interface(interface: str) -> str:
    if not INTERFACE_PATTERN.fullmatch(interface):
        raise ValueError(f"Invalid network interface name: {interface!r}")
    return interface


def sudo_run(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run one non-shell privileged command."""
    return subprocess.run(
        ["sudo", *args],
        check=check,
        text=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


@dataclass(frozen=True)
class NetworkSample:
    elapsed_s: float
    bandwidth_kbps: int
    latency_ms: int


class BidirectionalNetworkShaper(threading.Thread):
    """Apply matching netem profiles to egress and redirected ingress traffic."""

    def __init__(
        self,
        interface: str,
        *,
        bandwidth_range: tuple[int, int],
        latency_range: tuple[int, int],
        interval_s: float = 1.0,
        seed: int | None = None,
        ifb_interface: str = "ifb-netqoe0",
    ) -> None:
        super().__init__(daemon=True)
        self.interface = _validate_interface(interface)
        self.ifb_interface = _validate_interface(ifb_interface)
        self.bandwidth_range = bandwidth_range
        self.latency_range = latency_range
        self.interval_s = interval_s
        self._random = random.Random(seed)
        self._stop_event = threading.Event()
        self._started_at = 0.0
        self.error: Exception | None = None
        self.history: list[NetworkSample] = []

    def __enter__(self) -> Self:
        try:
            self._setup()
        except BaseException:
            # __exit__ never runs if __enter__ raises, so undo any partial
            # IFB device or qdisc state before propagating.
            self._cleanup()
            raise
        self._started_at = time.monotonic()
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop()
        self.join(timeout=max(5.0, self.interval_s * 2))
        self._cleanup()
        if exc_type is None and self.error is not None:
            raise RuntimeError("Network shaping stopped unexpectedly") from self.error

    def _setup(self) -> None:
        sudo_run("modprobe", "ifb")
        sudo_run(
            "ip",
            "link",
            "add",
            self.ifb_interface,
            "type",
            "ifb",
            check=False,
        )
        sudo_run("ip", "link", "set", "dev", self.ifb_interface, "up")
        self._cleanup_qdiscs()
        sudo_run("tc", "qdisc", "add", "dev", self.interface, "handle", "ffff:", "ingress")
        sudo_run(
            "tc",
            "filter",
            "add",
            "dev",
            self.interface,
            "parent",
            "ffff:",
            "protocol",
            "all",
            "u32",
            "match",
            "u32",
            "0",
            "0",
            "action",
            "mirred",
            "egress",
            "redirect",
            "dev",
            self.ifb_interface,
        )

    def _cleanup_qdiscs(self) -> None:
        sudo_run("tc", "qdisc", "del", "dev", self.interface, "root", check=False)
        sudo_run("tc", "qdisc", "del", "dev", self.interface, "ingress", check=False)
        sudo_run("tc", "qdisc", "del", "dev", self.ifb_interface, "root", check=False)

    def _cleanup(self) -> None:
        self._cleanup_qdiscs()
        sudo_run("ip", "link", "set", "dev", self.ifb_interface, "down", check=False)
        sudo_run("ip", "link", "delete", self.ifb_interface, "type", "ifb", check=False)

    def _apply(self, bandwidth_kbps: int, latency_ms: int) -> None:
        netem = (
            "root",
            "netem",
            "delay",
            f"{latency_ms}ms",
            "rate",
            f"{bandwidth_kbps}kbit",
        )
        sudo_run("tc", "qdisc", "replace", "dev", self.interface, *netem)
        sudo_run("tc", "qdisc", "replace", "dev", self.ifb_interface, *netem)

    def run(self) -> None:
        try:
            while not self._stop_event.is_set():
                bandwidth = self._random.randint(*self.bandwidth_range)
                latency = self._random.randint(*self.latency_range)
                self._apply(bandwidth, latency)
                self.history.append(
                    NetworkSample(
                        elapsed_s=time.monotonic() - self._started_at,
                        bandwidth_kbps=bandwidth,
                        latency_ms=latency,
                    )
                )
                self._stop_event.wait(self.interval_s)
        except Exception as exc:  # Propagated by __exit__ after cleanup.
            self.error = exc
            self._stop_event.set()

    def stop(self) -> None:
        self._stop_event.set()

    def write_history(self, path: Path) -> None:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=NetworkSample.__dataclass_fields__)
            writer.writeheader()
            writer.writerows(asdict(sample) for sample in self.history)


class PacketCapture:
    """Ensure tcpdump is terminated and reaped on every exit path."""

    def __init__(self, interface: str, output: Path) -> None:
        self.interface = _validate_interface(interface)
        self.output = output
        self.process: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> Self:
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.process = subprocess.Popen(
            ["sudo", "tcpdump", "-U", "-i", self.interface, "-w", str(self.output)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.5)
        if self.process.poll() is not None:
            raise RuntimeError("tcpdump exited before capture started")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)


def create_experiment_dir(root: Path, workload: str, sequence: int) -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = root / workload / f"experiment_{sequence:03d}_{timestamp}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def record_manifest(
    path: Path,
    *,
    workload: str,
    status: str,
    interface: str,
    parameters: dict[str, Any],
    error: str | None = None,
) -> None:
    write_json(
        path,
        {
            "schema_version": 1,
            "workload": workload,
            "status": status,
            "captured_at_utc": datetime.now(UTC).isoformat(),
            "interface": interface,
            "parameters": parameters,
            "error": error,
        },
    )

