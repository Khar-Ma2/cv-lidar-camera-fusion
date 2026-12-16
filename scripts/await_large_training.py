"""Start the GPU pair only after the separately running dataset preparation succeeds."""

import argparse
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation-pid", type=int, required=True)
    parser.add_argument("--timeout-minutes", type=float, default=120)
    args = parser.parse_args()
    started = time.monotonic()
    manifest = Path("data/prepared-kitti-large/manifest.json")
    print("Waiting for complete larger-data manifest; no training before validation", flush=True)
    while not manifest.is_file():
        process = Path(f"/proc/{args.preparation_pid}/stat")
        if not process.exists() or process.read_text().rsplit(") ", 1)[1].split()[0] == "Z":
            raise RuntimeError(
                "Data preparation stopped without a completed manifest; inspect its log"
            )
        if time.monotonic() - started > args.timeout_minutes * 60:
            raise TimeoutError("Dataset preparation timed out; no training started")
        time.sleep(15)
    subprocess.run([sys.executable, "-u", "scripts/train_large_kitti.py"], check=True)


if __name__ == "__main__":
    main()
