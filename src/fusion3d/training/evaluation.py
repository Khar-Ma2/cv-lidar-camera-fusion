"""Evaluate shared inputs with pixel-weighted metrics and reproducible report artifacts."""

import hashlib
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from fusion3d.config import Config
from fusion3d.data.dataset import load_manifest
from fusion3d.data.prepare import sha256, write_json
from fusion3d.models.multiscale import build_model
from fusion3d.training.baselines import interpolate
from fusion3d.training.engine import make_dataset, move_batch, predict
from fusion3d.training.metrics import DepthMetrics, DistanceMetrics
from fusion3d.training.runtime import environment, seed_everything
from fusion3d.viz.render import save_panel


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = Config(**{**checkpoint["config"], "crop": tuple(checkpoint["config"]["crop"])})
    model = build_model(
        checkpoint["identity"]["variant"], config.architecture, train_backbone=config.train_backbone
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, config, checkpoint["identity"]


def compare(m0_path, m1_path, split, output, manifest=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m0, config, identity = load_model(m0_path, device)
    m1, other_config, other_identity = load_model(m1_path, device)
    if m0.variant != "m0" or m1.variant != "m1":
        raise ValueError("Expected M0 and M1 checkpoints in that order")
    for key in ("seed", "sampler_mode", "sampler_rows", "sampler_probability", "development"):
        if getattr(config, key) != getattr(other_config, key):
            raise ValueError(f"Evaluation protocols differ: {key}")
    if identity["manifest_sha256"] != other_identity["manifest_sha256"]:
        raise ValueError("Checkpoints refer to different datasets")
    if manifest is not None:
        config = replace(config, manifest=manifest)
    if sha256(config.manifest) != identity["manifest_sha256"]:
        raise ValueError("Manifest changed since training")
    seed_everything(config.seed, config.threads)
    result = evaluate_methods(config, split, output, {"M0": m0, "M1": m1}, device)
    result["checkpoints"] = {"M0": sha256(m0_path), "M1": sha256(m1_path)}
    write_json(Path(output) / "metrics.json", result)
    return result


def compare_baselines(config, split, output, limit=None):
    if limit is not None and limit < 1:
        raise ValueError("Frame limit must be positive")
    return evaluate_methods(config, split, output, {}, torch.device("cpu"), limit)


@torch.inference_mode()
def evaluate_methods(config, split, output, models, device, limit=None):
    output = Path(output)
    if (output / "metrics.json").exists():
        raise ValueError("Evaluation output already exists; use a new directory")
    load_manifest(config.manifest, verify_files=True, verify_split=split)
    dataset = make_dataset(config, split)
    if split == "fit":
        raise ValueError("Evaluation requires dev or test")
    if limit is not None:
        dataset = Subset(dataset, range(min(limit, len(dataset))))
    loader = DataLoader(dataset, batch_size=1)
    methods = ["B1", "B2", *models]
    metrics = {method: {mask: DepthMetrics() for mask in ("held", "mask_t")} for method in methods}
    distances = {method: DistanceMetrics() for method in methods}
    frame_masks, mask_archive, timings = [], {}, dict.fromkeys(methods, 0.0)
    fallback = 0
    started = time.monotonic()
    for index, batch in enumerate(loader):
        sparse = batch["sparse"][0, 0].numpy()
        outputs = {}
        for method, linear in (("B1", False), ("B2", True)):
            start = time.monotonic()
            prediction, used_fallback = interpolate(sparse, linear=linear)
            timings[method] += time.monotonic() - start
            fallback += int(method == "B2" and used_fallback)
            outputs[method] = torch.from_numpy(prediction)[None, None].to(device)
        masks = np.packbits(batch["mask_in"].numpy().astype(bool)).tobytes()
        mask_archive[batch["id"][0]] = np.frombuffer(masks, dtype=np.uint8)
        frame_masks.append(
            {
                "id": batch["id"][0],
                "shape": list(sparse.shape),
                "mask_sha256": hashlib.sha256(masks).hexdigest(),
            }
        )
        batch = move_batch(batch, device)
        for method, model in models.items():
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.monotonic()
            outputs[method] = predict(model, batch)
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings[method] += time.monotonic() - start
        for method, prediction in outputs.items():
            for mask, accumulator in metrics[method].items():
                accumulator.update(prediction, batch["target"], batch[mask])
            distances[method].update(prediction, batch["target"], batch["held"])
            if index < 3:
                output.mkdir(parents=True, exist_ok=True)
                image = np.rint(batch["image"][0].cpu().numpy().transpose(1, 2, 0) * 255).astype(
                    np.uint8
                )
                save_panel(
                    output / f"{method}_{index:02d}.png",
                    image,
                    sparse * 80,
                    prediction[0, 0].cpu().numpy() * 80,
                    batch["target"][0, 0].cpu().numpy() * 80,
                    prediction_title=f"{method} depth (m)",
                )
    result = {
        "split": split,
        "manifest_sha256": sha256(config.manifest),
        "development": config.development,
        "config": config.to_dict(),
        "environment": environment(),
        "evaluation_device": str(device),
        "frames": frame_masks,
        "b2_fallback_frames": fallback,
        "seconds_by_method": timings,
        "total_seconds": time.monotonic() - started,
        "metrics": {
            method: {mask: item.result() for mask, item in values.items()}
            for method, values in metrics.items()
        },
        "distance_bins_held": {method: item.result() for method, item in distances.items()},
    }
    write_json(output / "metrics.json", result)
    np.savez_compressed(output / "input_masks.npz", **mask_archive)
    lines = ["| Method | Mask | MAE (m) | RMSE (m) | Pixels |", "|---|---|---:|---:|---:|"]
    for method, values in result["metrics"].items():
        for mask, value in values.items():
            lines.append(
                f"| {method} | {mask} | {value['mae_m']:.4f} | "
                f"{value['rmse_m']:.4f} | {value['pixels']} |"
            )
    (output / "metrics.md").write_text("\n".join(lines) + "\n")
    save_distance_plot(output / "error_by_distance.png", result["distance_bins_held"])
    return result


def save_distance_plot(path, bins):
    from matplotlib import pyplot as plt

    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    for method, values in bins.items():
        axis.plot(
            [item["lower_m"] + 5 for item in values],
            [np.nan if item["mae_m"] is None else item["mae_m"] for item in values],
            marker="o",
            label=method,
        )
    axis.set(xlabel="Target depth bin centre (m)", ylabel="MAE on held-out pixels (m)")
    axis.legend()
    axis.grid(alpha=0.3)
    fig.savefig(path, dpi=120)
    plt.close(fig)
