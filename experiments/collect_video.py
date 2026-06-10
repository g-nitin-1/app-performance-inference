#!/usr/bin/env python3
"""Collect DASH player QoE ground truth and packet traces."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait

from netqoe.experiments.system import (
    BidirectionalNetworkShaper,
    PacketCapture,
    create_experiment_dir,
    record_manifest,
)

VIDEO_SOURCES = (
    "https://dash.akamaized.net/akamai/bbb_30fps/bbb_30fps.mpd",
    "https://dash.akamaized.net/envivio/EnvivioDash3/manifest.mpd",
    "https://livesim.dashif.org/livesim/testpic_2s/Manifest.mpd",
)
DASH_PLAYER_URL = (
    "https://reference.dashif.org/dash.js/v4.7.0/"
    "samples/dash-if-reference-player/index.html"
)


def collect_one(
    sequence: int,
    *,
    interface: str,
    output_root: Path,
    profile: Path,
    manifest_url: str,
    duration_s: int,
    seed: int,
    headless: bool,
) -> None:
    experiment = create_experiment_dir(output_root, "video", sequence)
    parameters = {
        "manifest_url": manifest_url,
        "duration_s": duration_s,
        "seed": seed,
        "dash_player_url": DASH_PLAYER_URL,
    }
    profile.mkdir(parents=True, exist_ok=True)
    options = webdriver.ChromeOptions()
    options.add_argument(f"--user-data-dir={profile.resolve()}")
    options.add_argument("--autoplay-policy=no-user-gesture-required")
    options.add_argument("--no-sandbox")
    if headless:
        options.add_argument("--headless=new")
    options.set_capability("goog:loggingPrefs", {"performance": "ALL"})
    driver: webdriver.Chrome | None = None
    shaper = BidirectionalNetworkShaper(
        interface,
        bandwidth_range=(500, 5_000),
        latency_range=(20, 100),
        seed=seed,
    )

    try:
        rows: list[dict[str, float | int]] = []
        with shaper, PacketCapture(interface, experiment / "capture.pcap"):
            driver = webdriver.Chrome(options=options)
            driver.get(DASH_PLAYER_URL)
            url_box = WebDriverWait(driver, 20).until(
                lambda browser: browser.find_element(
                    By.CSS_SELECTOR, "input[ng-model='selectedItem.url']"
                )
            )
            url_box.clear()
            url_box.send_keys(manifest_url)
            driver.find_element(By.XPATH, "//button[normalize-space()='Load']").click()
            WebDriverWait(driver, 20).until(
                lambda browser: browser.execute_script(
                    "const v=document.querySelector('video'); return v && v.readyState >= 2;"
                )
            )

            started = time.perf_counter()
            while time.perf_counter() - started < duration_s:
                sample = driver.execute_script(
                    """
                    const video = document.querySelector('video');
                    let buffer = 0;
                    if (typeof player !== 'undefined' && player.isReady()) {
                      buffer = player.getDashMetrics()?.getCurrentBufferLevel('video') || 0;
                    }
                    return {
                      buffer: buffer,
                      resolution: video?.videoHeight || 0,
                      currentTime: video?.currentTime || 0,
                      paused: video?.paused ?? true
                    };
                    """
                )
                rows.append(
                    {
                        "timestamp_ms": round((time.perf_counter() - started) * 1_000),
                        "buffer_level_s": float(sample["buffer"]),
                        "resolution_height_p": int(sample["resolution"]),
                        "playback_position_s": float(sample["currentTime"]),
                        "paused": int(bool(sample["paused"])),
                    }
                )
                time.sleep(1)
            performance_logs = driver.get_log("performance")

        with (experiment / "player_metrics.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=(
                    "timestamp_ms",
                    "buffer_level_s",
                    "resolution_height_p",
                    "playback_position_s",
                    "paused",
                ),
            )
            writer.writeheader()
            writer.writerows(rows)
        (experiment / "chrome_performance_log.json").write_text(
            json.dumps(performance_logs, indent=2), encoding="utf-8"
        )
        shaper.write_history(experiment / "network_profile.csv")
        record_manifest(
            experiment / "manifest.json",
            workload="video",
            status="complete",
            interface=interface,
            parameters=parameters,
        )
        print(experiment)
    except Exception as exc:
        shaper.write_history(experiment / "network_profile.csv")
        record_manifest(
            experiment / "manifest.json",
            workload="video",
            status="failed",
            interface=interface,
            parameters=parameters,
            error=str(exc),
        )
        raise
    finally:
        if driver is not None:
            driver.quit()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interface", required=True)
    parser.add_argument("--profile", type=Path, default=Path(".browser-profile/dash"))
    parser.add_argument("--output", type=Path, default=Path("data/collected-v1"))
    parser.add_argument("--experiments", type=int, default=50)
    parser.add_argument("--duration", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()

    randomizer = random.Random(args.seed)
    for sequence in range(1, args.experiments + 1):
        collect_one(
            sequence,
            interface=args.interface,
            output_root=args.output,
            profile=args.profile,
            manifest_url=randomizer.choice(VIDEO_SOURCES),
            duration_s=args.duration,
            seed=randomizer.randrange(2**32),
            headless=args.headless,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
