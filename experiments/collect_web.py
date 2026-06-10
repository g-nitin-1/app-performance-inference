#!/usr/bin/env python3
"""Collect page-load ground truth and packet traces under controlled conditions."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.support.ui import WebDriverWait

from netqoe.experiments.system import (
    BidirectionalNetworkShaper,
    PacketCapture,
    create_experiment_dir,
    record_manifest,
)


def load_sites(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = csv.reader(handle)
        sites = [row[1].strip() for row in rows if len(row) >= 2 and row[1].startswith("http")]
    if not sites:
        raise ValueError(f"No URLs found in {path}")
    return sites


def build_driver(headless: bool) -> webdriver.Chrome:
    options = webdriver.ChromeOptions()
    options.add_argument("--incognito")
    options.add_argument("--no-sandbox")
    if headless:
        options.add_argument("--headless=new")
    options.set_capability("goog:loggingPrefs", {"performance": "ALL"})
    return webdriver.Chrome(options=options)


def collect_one(
    sequence: int,
    *,
    interface: str,
    output_root: Path,
    site: str,
    seed: int,
    headless: bool,
) -> None:
    experiment = create_experiment_dir(output_root, "web", sequence)
    parameters = {"url": site, "seed": seed}
    driver: webdriver.Chrome | None = None
    shaper = BidirectionalNetworkShaper(
        interface,
        bandwidth_range=(100, 4_000),
        latency_range=(20, 200),
        seed=seed,
    )
    try:
        with shaper, PacketCapture(interface, experiment / "capture.pcap"):
            driver = build_driver(headless)
            driver.set_page_load_timeout(60)
            started = time.perf_counter()
            driver.get(site)
            WebDriverWait(driver, 15).until(
                lambda browser: browser.execute_script("return document.readyState") == "complete"
            )
            wall_time_ms = (time.perf_counter() - started) * 1_000
            navigation = driver.execute_script(
                "return performance.getEntriesByType('navigation')[0]?.toJSON() || null"
            )
            performance_logs = driver.get_log("performance")

        with (experiment / "page_load.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=("url", "wall_time_ms", "load_event_ms"))
            writer.writeheader()
            writer.writerow(
                {
                    "url": site,
                    "wall_time_ms": round(wall_time_ms, 3),
                    "load_event_ms": navigation.get("duration") if navigation else None,
                }
            )
        (experiment / "chrome_performance_log.json").write_text(
            json.dumps(performance_logs, indent=2), encoding="utf-8"
        )
        shaper.write_history(experiment / "network_profile.csv")
        record_manifest(
            experiment / "manifest.json",
            workload="web",
            status="complete",
            interface=interface,
            parameters=parameters,
        )
        print(experiment)
    except Exception as exc:
        shaper.write_history(experiment / "network_profile.csv")
        record_manifest(
            experiment / "manifest.json",
            workload="web",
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
    parser.add_argument("--sites", type=Path, default=Path("configs/sites.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/collected-v1"))
    parser.add_argument("--experiments", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()

    sites = load_sites(args.sites)
    randomizer = random.Random(args.seed)
    for sequence in range(1, args.experiments + 1):
        collect_one(
            sequence,
            interface=args.interface,
            output_root=args.output,
            site=randomizer.choice(sites),
            seed=randomizer.randrange(2**32),
            headless=args.headless,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

