"""Record the actual browser application while it runs inference and displays its outputs."""

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--output", type=Path, default=Path("outputs/submission"))
    args = parser.parse_args()
    recording = args.output / "recording"
    screens = recording / "screenshots"
    screens.mkdir(parents=True, exist_ok=True)
    errors, events = [], []
    started = time.perf_counter()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        context = browser.new_context(
            viewport={"width": 1440, "height": 900},
            record_video_dir=str(recording / "raw"),
            record_video_size={"width": 1440, "height": 900},
            device_scale_factor=1,
        )
        page = context.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))

        def mark(label):
            events.append({"seconds": time.perf_counter() - started, "action": label})
            print(label, flush=True)

        page.goto(args.url, wait_until="networkidle")
        page.wait_for_selector("#frame option", state="attached")
        page.screenshot(path=str(screens / "inputs.png"))
        mark("Відкрито програму з реальними вхідними даними")
        page.wait_for_timeout(6000)
        page.click("#start")
        mark("Натиснуто запуск фактичного inference M0/M1")
        page.wait_for_function(
            "document.querySelector('#status').textContent === 'Результати готові'",
            timeout=300000,
        )
        mark("Справжній процес inference завершився")
        page.wait_for_timeout(2500)
        page.click('[data-tab="depth"]')
        page.wait_for_timeout(5500)
        page.screenshot(path=str(screens / "depth-m0.png"))
        page.select_option("#variant", "m1")
        page.wait_for_timeout(4500)
        mark("Порівняно карти глибини M0 та M1")
        page.click('[data-tab="cloud"]')
        page.wait_for_function("document.querySelector('#cloudnote').textContent.includes('точок')")
        page.wait_for_timeout(7000)
        page.screenshot(path=str(screens / "cloud-m1.png"))
        page.select_option("#variant", "m0")
        page.wait_for_timeout(7000)
        page.screenshot(path=str(screens / "cloud-m0.png"))
        mark("Показано обертання обчислених хмар точок")
        page.select_option("#support", "full")
        page.wait_for_timeout(6000)
        page.screenshot(path=str(screens / "cloud-full.png"))
        page.select_option("#support", "supported")
        for index in (1, 2):
            page.select_option("#frame", index=index)
            page.wait_for_timeout(6500)
        mark("Переглянуто результати всіх трьох кадрів")
        page.click('[data-tab="metrics"]')
        page.wait_for_timeout(9000)
        page.screenshot(path=str(screens / "test-metrics.png"))
        mark("Показано опубліковані метрики всіх 251 test-кадрів")
        video = page.video
        context.close()
        path = Path(video.path())
        browser.close()
    if errors:
        raise RuntimeError(f"Browser errors during recording: {errors}")
    original = recording / "browser-recording.webm"
    shutil.copyfile(path, original)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(original),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(args.output / "demonstration.mp4"),
        ],
        check=True,
    )
    metadata = {
        "url": args.url,
        "events": events,
        "browser_errors": errors,
        "recording": "Playwright recording of the real application viewport",
        "voiceover": False,
        "synthetic_program_output": False,
        "original_file": "recording/browser-recording.webm",
    }
    (recording / "recording.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    print("Recorded video:", args.output / "demonstration.mp4", flush=True)


if __name__ == "__main__":
    main()
