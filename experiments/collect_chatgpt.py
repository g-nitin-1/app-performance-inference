#!/usr/bin/env python3
"""Collect interactive AI response latency and packet traces."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

from selenium import webdriver
from selenium.common.exceptions import TimeoutException
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait

from netqoe.experiments.system import (
    BidirectionalNetworkShaper,
    PacketCapture,
    create_experiment_dir,
    record_manifest,
)


def load_prompts(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        prompts = [row[0].strip() for row in csv.reader(handle) if row and row[0].strip()]
    if not prompts:
        raise ValueError(f"No prompts found in {path}")
    return prompts


STOP_BUTTON_SELECTOR = "[data-testid='stop-button']"


def wait_for_response_completion(driver: webdriver.Chrome, *, timeout_s: int = 120) -> None:
    """Block until one response finishes generating.

    The stop button is present only while a response streams. If it never
    appears we cannot time generation, so raise rather than let the
    immediately-absent button register as an instant completion.
    """
    wait = WebDriverWait(driver, timeout_s)
    try:
        wait.until(lambda browser: browser.find_elements(By.CSS_SELECTOR, STOP_BUTTON_SELECTOR))
    except TimeoutException as exc:
        raise RuntimeError(
            "Response generation never started; stop button not observed."
        ) from exc
    wait.until(lambda browser: not browser.find_elements(By.CSS_SELECTOR, STOP_BUTTON_SELECTOR))


def wait_for_prompt_box(driver: webdriver.Chrome, timeout_s: int = 300):
    selectors = (
        (By.ID, "prompt-textarea"),
        (By.CSS_SELECTOR, "div[contenteditable='true']"),
        (By.CSS_SELECTOR, "textarea[placeholder*='Message']"),
    )
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for by, selector in selectors:
            for element in driver.find_elements(by, selector):
                if element.is_displayed() and element.is_enabled():
                    return element
        time.sleep(2)
    raise TimeoutError("Chat input was not available after the interactive login window.")


def collect_one(
    sequence: int,
    *,
    interface: str,
    output_root: Path,
    profile: Path,
    prompt: str,
    seed: int,
) -> None:
    experiment = create_experiment_dir(output_root, "interactive-ai", sequence)
    parameters = {"prompt": prompt, "seed": seed}
    profile.mkdir(parents=True, exist_ok=True)
    options = webdriver.ChromeOptions()
    options.add_argument(f"--user-data-dir={profile.resolve()}")
    options.add_argument("--no-sandbox")
    options.set_capability("goog:loggingPrefs", {"performance": "ALL"})
    driver: webdriver.Chrome | None = None
    shaper = BidirectionalNetworkShaper(
        interface,
        bandwidth_range=(100, 4_000),
        latency_range=(20, 200),
        seed=seed,
    )

    try:
        with shaper, PacketCapture(interface, experiment / "capture.pcap"):
            driver = webdriver.Chrome(options=options)
            driver.get("https://chatgpt.com/")
            prompt_box = wait_for_prompt_box(driver)
            prompt_box.click()
            prompt_box.send_keys(prompt)
            started = time.perf_counter()
            prompt_box.send_keys(Keys.ENTER)
            wait_for_response_completion(driver)
            response_time_ms = (time.perf_counter() - started) * 1_000
            performance_logs = driver.get_log("performance")

        with (experiment / "response_time.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=("prompt", "response_time_ms"))
            writer.writeheader()
            writer.writerow({"prompt": prompt, "response_time_ms": round(response_time_ms, 3)})
        (experiment / "chrome_performance_log.json").write_text(
            json.dumps(performance_logs, indent=2), encoding="utf-8"
        )
        shaper.write_history(experiment / "network_profile.csv")
        record_manifest(
            experiment / "manifest.json",
            workload="interactive-ai",
            status="complete",
            interface=interface,
            parameters=parameters,
        )
        print(experiment)
    except Exception as exc:
        shaper.write_history(experiment / "network_profile.csv")
        record_manifest(
            experiment / "manifest.json",
            workload="interactive-ai",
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
    parser.add_argument("--prompts", type=Path, default=Path("configs/prompts.txt"))
    parser.add_argument("--profile", type=Path, default=Path(".browser-profile/chatgpt"))
    parser.add_argument("--output", type=Path, default=Path("data/collected-v1"))
    parser.add_argument("--experiments", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prompts = load_prompts(args.prompts)
    randomizer = random.Random(args.seed)
    for sequence in range(1, args.experiments + 1):
        collect_one(
            sequence,
            interface=args.interface,
            output_root=args.output,
            profile=args.profile,
            prompt=randomizer.choice(prompts),
            seed=randomizer.randrange(2**32),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
