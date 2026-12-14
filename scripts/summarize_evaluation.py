"""Compute the test comparison and checkpoint-selection audit from saved experiment files."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from fusion3d.data.prepare import sha256, write_json


def summarize(output, runs, card_template="docs/HF_MODEL_CARD.md"):
    output, runs = Path(output), Path(runs)
    result = json.loads((output / "metrics.json").read_text())
    if result["split"] != "test":
        raise ValueError("Expected the fixed test evaluation")
    frames = len(result["frames"])
    methods = result["metrics"]
    pixel_counts = {value["held"]["pixels"] for value in methods.values()}
    if len(pixel_counts) != 1:
        raise ValueError("Methods were evaluated on different pixel counts")
    training = {}
    for variant in ("m0", "m1"):
        run = runs / variant
        with (run / "metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        scores = np.array([float(row["dev_mae_m"]) for row in rows])
        best_index = int(np.argmin(scores))
        checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        if checkpoint["epoch"] != int(rows[best_index]["epoch"]) + 1:
            raise ValueError(f"Checkpoint selection differs from dev minimum: {variant}")
        if sha256(run / "best.pt") != result["checkpoints"][variant.upper()]:
            raise ValueError(f"Evaluation used a different checkpoint: {variant}")
        config = json.loads((run / "config.json").read_text())
        if len(rows) != config["epochs"]:
            raise ValueError(f"Training did not complete: {variant}")
        training[variant] = {
            "completed_epochs": len(rows),
            "best_epoch": checkpoint["epoch"],
            "best_dev_mae_m": float(scores[best_index]),
            "elapsed_minutes": float(np.divide(float(rows[-1]["elapsed_seconds"]), 60)),
            "checkpoint_sha256": sha256(run / "best.pt"),
        }
    m0 = np.float64(methods["M0"]["held"]["mae_m"])
    m1 = np.float64(methods["M1"]["held"]["mae_m"])
    camera_change = float(np.multiply(np.divide(m1 - m0, m1), 100))
    summary = {
        "evaluation_sha256": sha256(output / "metrics.json"),
        "manifest_sha256": result["manifest_sha256"],
        "frames": frames,
        "evaluation_device": result["evaluation_device"],
        "held_pixels": next(iter(pixel_counts)),
        "training": training,
        "camera_mae_reduction_percent": camera_change,
        "mean_prediction_ms": {
            name: float(np.multiply(np.divide(seconds, frames), 1000))
            for name, seconds in result["seconds_by_method"].items()
        },
        "assumptions": [
            "Best checkpoints selected by dev held-out MAE, without test selection",
            "Pixel-weighted test metrics, identical frames and real sparse LiDAR for all methods",
            "Single seed and one held-out drive; no generalization or significance claim",
            "Timing includes first invocation; no dedicated warm-up or end-to-end benchmark",
            "Development protocol; raw LiDAR calibration SC-K remains unverified",
        ],
    }
    write_json(output / "summary.json", summary)
    lines = [
        "# KITTI: test evaluation",
        "",
        f"Test frames: {frames}. Held-out target pixels: {summary['held_pixels']}.",
        f"Evaluation device: {result['evaluation_device']}.",
        "",
        "| Method | Held MAE (m) | Held RMSE (m) | All target MAE (m) | Mean prediction (ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("B1", "B2", "M1", "M0"):
        values = methods[name]
        lines.append(
            f"| {name} | {values['held']['mae_m']:.4f} | {values['held']['rmse_m']:.4f} | "
            f"{values['mask_t']['mae_m']:.4f} | {summary['mean_prediction_ms'][name]:.2f} |"
        )
    lines += [
        "",
        f"Camera MAE reduction relative to M1: {camera_change:+.2f}% (negative means worse).",
        "",
        "| Variant | Completed epochs | Best epoch by dev | Best dev MAE (m) | Training (min) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, values in training.items():
        lines.append(
            f"| {name.upper()} | {values['completed_epochs']} | {values['best_epoch']} | "
            f"{values['best_dev_mae_m']:.4f} | {values['elapsed_minutes']:.2f} |"
        )
    lines += ["", *[f"- {item}." for item in summary["assumptions"]], ""]
    (output / "summary.md").write_text("\n".join(lines))
    mae_winner = min(methods, key=lambda name: methods[name]["held"]["mae_m"])
    rmse_winner = min(methods, key=lambda name: methods[name]["held"]["rmse_m"])
    interpretation = (
        "У цьому прогоні додавання RGB не покращило MAE на відкладених пікселях."
        if m0 >= m1
        else "У цьому прогоні додавання RGB зменшило MAE на відкладених пікселях."
    )
    interpretation += (
        f" Найменший MAE має {mae_winner}, найменший RMSE — {rmse_winner}."
        " Це результат одного фіксованого експерименту; загальна перевага методу не доведена."
    )
    (output / "model-card.md").write_text(
        Path(card_template).read_text()
        + "\n## Результат фіксованого test\n\n"
        + interpretation
        + "\n\n"
        + "\n".join(lines)
    )
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/kitti-test")
    parser.add_argument("--runs", default="checkpoints/kitti-development")
    parser.add_argument("--model-card-template", default="docs/HF_MODEL_CARD.md")
    args = parser.parse_args()
    summarize(args.output, args.runs, args.model_card_template)
