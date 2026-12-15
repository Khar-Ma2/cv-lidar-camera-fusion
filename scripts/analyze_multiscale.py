"""Analyze frozen training logs, parameter allocation and dev errors without training."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
from huggingface_hub import hf_hub_download

from fusion3d.data.prepare import write_json
from fusion3d.models.multiscale import build_model

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def analyze(repo, revision, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    def fetch(name):
        return Path(hf_hub_download(repo, name, revision=revision, token=False))

    evaluation = json.loads(fetch("evaluations/kitti-multiscale-dev/metrics.json").read_text())
    result = {"repo_id": repo, "revision": revision, "models": {}, "test_used": False}
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for variant in ("rgb", "m1", "m0"):
        rows = list(csv.DictReader(fetch(f"runs/kitti-multiscale/{variant}/metrics.csv").open()))
        loss_m = np.multiply([float(row["loss"]) for row in rows], 80)
        dev = np.array([float(row["dev_mae_m"]) for row in rows])
        groups = defaultdict(int)
        for name, parameter in build_model(variant, "multiscale").named_parameters():
            group = (
                ".".join(name.split(".")[:2]) if name.startswith("encoders") else name.split(".")[0]
            )
            groups[group] += parameter.numel()
        result["models"][variant] = {
            "parameters_by_module": dict(groups),
            "best_epoch": int(np.argmin(dev)) + 1,
            "last_five_mean_fit_all_valid_mae_m": float(np.mean(loss_m[-5:])),
            "best_dev_held_mae_m": float(np.min(dev)),
            "last_five_dev_mae_m": dev[-5:].tolist(),
            "last_five_dev_slope_m_per_epoch": float(np.polyfit(np.arange(5), dev[-5:], 1)[0]),
        }
        epochs = np.arange(1, len(rows) + 1)
        axes[0].plot(epochs, loss_m, label=variant.upper())
        axes[1].plot(epochs, dev, label=variant.upper())
    for axis, title in zip(
        axes,
        ("Fit: augmented crops, all valid pixels", "Dev: full frames, held pixels"),
        strict=True,
    ):
        axis.set(xlabel="Epoch", ylabel="MAE (m)", yscale="log", title=title)
        axis.legend()
        axis.grid(alpha=0.3)
    figure.savefig(output / "curves.png", dpi=140)
    plt.close(figure)
    models = result["models"]
    result["capacity"] = {
        "fusion_depth_encoder_vs_m1_ratio": float(
            np.divide(
                models["m0"]["parameters_by_module"]["encoders.depth"],
                models["m1"]["parameters_by_module"]["encoders.depth"],
            )
        ),
        "fit_mae_increase_percent_last_five": float(
            np.multiply(
                np.subtract(
                    np.divide(
                        models["m0"]["last_five_mean_fit_all_valid_mae_m"],
                        models["m1"]["last_five_mean_fit_all_valid_mae_m"],
                    ),
                    1,
                ),
                100,
            )
        ),
    }
    result["distance_comparison"] = [
        {
            "lower_m": m0["lower_m"],
            "upper_m": m0["upper_m"],
            "M0_mae_m": m0["mae_m"],
            "M1_mae_m": m1["mae_m"],
            "M0_minus_M1_mae_m": float(np.subtract(m0["mae_m"], m1["mae_m"])),
        }
        for m0, m1 in zip(
            evaluation["distance_bins_held"]["M0"],
            evaluation["distance_bins_held"]["M1"],
            strict=True,
        )
    ]
    result["comparison_to_interpolation"] = {
        name: {
            f"M0_{metric}_change_percent": float(
                np.multiply(
                    np.subtract(
                        np.divide(
                            evaluation["metrics"]["M0"]["held"][metric],
                            evaluation["metrics"][name]["held"][metric],
                        ),
                        1,
                    ),
                    100,
                )
            )
            for metric in ("mae_m", "rmse_m")
        }
        for name in ("B1", "B2")
    }
    result["assumptions"] = [
        "Fit and dev errors use different masks, crops and augmentation; "
        "their gap is not a pure generalization estimate",
        "Encoder capacity is confounded with modality; "
        "causality requires a matched architecture ablation",
        "A downward final dev trend does not guarantee that additional epochs will improve results",
        "One seed and one dev drive; no independent test or significance claim",
    ]
    write_json(output / "analysis.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="kharma1/cv-lidar-camera-fusion")
    parser.add_argument("--revision", default="a3d005ce36f08cbc77951792b6d547a7a4f1dd6a")
    parser.add_argument("--output", default="outputs/kitti-multiscale-analysis")
    args = parser.parse_args()
    analyze(args.repo, args.revision, args.output)
