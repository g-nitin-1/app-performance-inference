from __future__ import annotations

import pytest

from netqoe.experiments import system


def test_shaper_cleans_up_when_setup_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failure during _setup must still tear down the IFB device.

    __exit__ never runs when __enter__ raises, so the cleanup has to happen
    inline; otherwise a partial setup leaks an IFB interface and qdiscs.
    """
    calls: list[tuple[str, ...]] = []

    def fake_sudo_run(*args: str, check: bool = True) -> None:
        calls.append(args)
        if args[:5] == ("tc", "qdisc", "add", "dev", "eth-test") and "ingress" in args:
            raise RuntimeError("simulated tc ingress failure")
        return None

    monkeypatch.setattr(system, "sudo_run", fake_sudo_run)
    shaper = system.BidirectionalNetworkShaper(
        "eth-test",
        bandwidth_range=(100, 200),
        latency_range=(10, 20),
    )

    with pytest.raises(RuntimeError, match="simulated tc ingress failure"):
        shaper.__enter__()

    assert ("ip", "link", "delete", "ifb-netqoe0", "type", "ifb") in calls
    assert shaper._started_at == 0.0
    assert not shaper.is_alive()


class _FakeDriver:
    """Minimal WebDriverWait target returning queued find_elements results."""

    def __init__(self, results: list[list[str]]) -> None:
        self._results = list(results)

    def find_elements(self, by: object, selector: str) -> list[str]:
        return self._results.pop(0) if self._results else []


def test_response_wait_fails_when_stop_button_never_appears() -> None:
    pytest.importorskip("selenium")
    from experiments.collect_chatgpt import wait_for_response_completion

    driver = _FakeDriver([])  # stop button is never present
    with pytest.raises(RuntimeError, match="never started"):
        wait_for_response_completion(driver, timeout_s=0.1)


def test_response_wait_completes_when_button_appears_then_clears() -> None:
    pytest.importorskip("selenium")
    from experiments.collect_chatgpt import wait_for_response_completion

    # Present once (generation started), then absent (generation finished).
    driver = _FakeDriver([["stop-button"], []])
    assert wait_for_response_completion(driver, timeout_s=5) is None
