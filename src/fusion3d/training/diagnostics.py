"""Dev-only RGB interventions on fixed checkpoints and identical depth inputs."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from fusion3d.data.dataset import load_manifest
from fusion3d.data.prepare import sha256, write_json
from fusion3d.training.engine import make_dataset, move_batch, predict
from fusion3d.training.evaluation import load_model
from fusion3d.training.metrics import DepthMetrics, DistanceMetrics
from fusion3d.training.runtime import environment, seed_everything

RGB_CASES = ("original", "spatial_mean", "zero", "horizontal_flip", "other_dev_frame")


def rgb_intervention(image, case, other=None):
    if case == "original":
        return image
    if case == "spatial_mean":
        return image.mean(dim=(-2, -1), keepdim=True).expand_as(image)
    if case == "zero":
        return torch.zeros_like(image)
    if case == "horizontal_flip":
        return image.flip(-1)
    if case == "other_dev_frame" and other is not None:
        if other.shape != image.shape:
            raise ValueError("Donor RGB must have the same shape")
        return other
    raise ValueError(f"Unknown RGB intervention or missing donor: {case}")


def optional_metrics(accumulator):
    return accumulator.result() if accumulator.count else None


@torch.inference_mode()
def diagnose_rgb(m0_path, m1_path, manifest, output, *, limit=None):
    output = Path(output)
    if output.exists():
        raise ValueError("Diagnostic output exists; use a new directory")
    if limit is not None and limit < 2:
        raise ValueError("At least two dev frames are needed for RGB swaps")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m0, config, identity = load_model(m0_path, device)
    m1, other_config, other_identity = load_model(m1_path, device)
    if m0.variant != "m0" or m1.variant != "m1":
        raise ValueError("Expected M0 and M1 checkpoints")
    if identity["manifest_sha256"] != other_identity["manifest_sha256"]:
        raise ValueError("Checkpoint manifests differ")
    if sha256(manifest) != identity["manifest_sha256"]:
        raise ValueError("Manifest changed since training")
    if config.seed != other_config.seed:
        raise ValueError("Checkpoint seeds differ")
    load_manifest(manifest, verify_files=True)
    config = replace(config, manifest=str(manifest))
    seed_everything(config.seed, config.threads)
    dataset = make_dataset(config, "dev")
    indices = np.arange(len(dataset))
    if limit is not None:
        indices = np.unique(np.linspace(0, len(dataset) - 1, min(limit, len(dataset)), dtype=int))
    if len(indices) < 2:
        raise ValueError("At least two dev frames are needed")
    # A seeded cycle gives every frame a different donor, without using fit or test RGB.
    order = np.random.default_rng(config.seed).permutation(indices)
    donors = dict(zip(order.tolist(), np.roll(order, 1).tolist(), strict=True))
    names = [f"M0_{case}" for case in RGB_CASES] + ["M1"]
    accumulators = {
        name: {mask: DepthMetrics() for mask in ("held", "mask_t", "rgb_edge", "rgb_flat")}
        for name in names
    }
    distances = {name: DistanceMetrics() for name in names}
    frames = []
    audit = {
        "rgb_min": 1.0,
        "rgb_max": 0.0,
        "sparse_min_valid_m": 80.0,
        "sparse_max_m": 0.0,
        "input_pixels": 0,
        "target_pixels": 0,
        "overlap_pixels": 0,
        "overlap_absolute_error_m": 0.0,
    }
    for position, index in enumerate(indices.tolist()):
        sample = dataset[index]
        donor = dataset[donors[index]]
        batch = {
            key: value.unsqueeze(0) if isinstance(value, torch.Tensor) else [value]
            for key, value in sample.items()
        }
        batch = move_batch(batch, device)
        image, sparse, target = batch["image"], batch["sparse"], batch["target"]
        if image.dtype != torch.float32 or not torch.isfinite(image).all():
            raise ValueError("Invalid RGB dtype or values")
        if image.min() < 0 or image.max() > 1:
            raise ValueError("RGB is outside [0,1]")
        if not torch.equal(batch["mask_in"].bool(), sparse > 0):
            raise ValueError("Input mask differs from sparse support")
        if not torch.equal(batch["held"], batch["mask_t"] & ~(sparse > 0)):
            raise ValueError("Held mask is inconsistent")
        edge = torch.zeros_like(target, dtype=torch.bool)
        edge[:, :, :, 1:] |= (image[:, :, :, 1:] - image[:, :, :, :-1]).abs().mean(1, True) > 0.1
        edge[:, :, 1:, :] |= (image[:, :, 1:, :] - image[:, :, :-1, :]).abs().mean(1, True) > 0.1
        masks = {
            "held": batch["held"],
            "mask_t": batch["mask_t"],
            "rgb_edge": batch["held"] & edge,
            "rgb_flat": batch["held"] & ~edge,
        }
        overlap = batch["mask_t"] & (sparse > 0)
        audit["rgb_min"] = min(audit["rgb_min"], image.min().item())
        audit["rgb_max"] = max(audit["rgb_max"], image.max().item())
        audit["sparse_min_valid_m"] = min(
            audit["sparse_min_valid_m"], sparse[sparse > 0].min().item() * 80
        )
        audit["sparse_max_m"] = max(audit["sparse_max_m"], sparse.max().item() * 80)
        audit["input_pixels"] += int((sparse > 0).sum())
        audit["target_pixels"] += int(batch["mask_t"].sum())
        audit["overlap_pixels"] += int(overlap.sum())
        audit["overlap_absolute_error_m"] += float(
            (sparse[overlap].double() - target[overlap].double()).abs().sum() * 80
        )
        predictions = {}
        for case in RGB_CASES:
            altered = rgb_intervention(image, case, donor["image"].unsqueeze(0).to(device))
            predictions[f"M0_{case}"] = predict(m0, {**batch, "image": altered})
        predictions["M1"] = predict(m1, batch)
        per_frame, changes = {}, {}
        for name, prediction in predictions.items():
            for mask, accumulator in accumulators[name].items():
                accumulator.update(prediction, target, masks[mask])
            distances[name].update(prediction, target, batch["held"])
            metric = DepthMetrics()
            metric.update(prediction, target, batch["held"])
            per_frame[name] = metric.result()
            changes[name] = float(
                (prediction[batch["held"]] - predictions["M0_original"][batch["held"]])
                .double()
                .abs()
                .mean()
                * 80
            )
        frames.append(
            {
                "id": sample["id"],
                "rgb_donor_id": donor["id"],
                "held": per_frame,
                "mean_prediction_change_m": changes,
            }
        )
        print(f"RGB diagnostics: {position + 1}/{len(indices)} {sample['id']}", flush=True)
    result = {
        "split": "dev",
        "manifest_sha256": sha256(manifest),
        "checkpoints": {"M0": sha256(m0_path), "M1": sha256(m1_path)},
        "environment": environment(),
        "frame_limit": limit,
        "audit": audit,
        "metrics": {
            name: {mask: optional_metrics(value) for mask, value in masks.items()}
            for name, masks in accumulators.items()
        },
        "distance_bins_held": {name: value.result() for name, value in distances.items()},
        "frames": frames,
        "assumptions": [
            "Only dev frames; original checkpoints and sparse/target inputs unchanged",
            "RGB edge: mean absolute channel difference to left or upper neighbour exceeds 0.1",
            "Altered RGB may be outside the training distribution",
            "Sensitivity to altered RGB is not evidence that RGB improves reconstruction",
            "One dev drive; frame results are correlated and are not independent trials",
        ],
    }
    output.mkdir(parents=True)
    write_json(output / "diagnostics.json", result)
    lines = [
        "# Fixed-checkpoint RGB diagnostics on dev",
        "",
        "| Input | Held MAE (m) | Held RMSE (m) | RGB-edge MAE (m) |",
        "|---|---:|---:|---:|",
    ]
    for name, masks in result["metrics"].items():
        held, edge = masks["held"], masks["rgb_edge"]
        edge_text = f"{edge['mae_m']:.4f}" if edge else "n/a"
        lines.append(f"| {name} | {held['mae_m']:.4f} | {held['rmse_m']:.4f} | {edge_text} |")
    lines += ["", *result["assumptions"], ""]
    (output / "diagnostics.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)
    return result
