"""Estimate equal-length M0/M1 runs from a measured first epoch, using NumPy."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def estimate(metrics, epochs, variants):
    if epochs < 1 or variants < 1:
        raise ValueError("Epoch and variant counts must be positive")
    content = Path(metrics).read_bytes()
    rows = list(csv.DictReader(content.decode().splitlines()))
    if not rows or int(rows[0]["epoch"]) != 0:
        raise ValueError("Metrics must include the first complete epoch")
    first_epoch = np.float64(rows[0]["elapsed_seconds"])
    if not np.isfinite(first_epoch) or first_epoch <= 0:
        raise ValueError("Invalid measured epoch duration")
    seconds = np.multiply(first_epoch, np.multiply(np.int64(epochs), np.int64(variants)))
    return {
        "metrics_sha256": hashlib.sha256(content).hexdigest(),
        "measured_first_epoch_seconds": float(first_epoch),
        "epochs_per_variant": epochs,
        "variants": variants,
        "estimated_total_minutes": float(np.divide(seconds, np.float64(60))),
        "assumptions": [
            "Both variants have the measured first-epoch duration on this GPU and dataset",
            "First-epoch elapsed time includes training and validation",
            "Data preparation, preflight, interruptions and final evaluation are excluded",
            "This is a timing estimate, not a guarantee or a quality prediction",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--variants", type=int, default=2)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = estimate(args.metrics, args.epochs, args.variants)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
