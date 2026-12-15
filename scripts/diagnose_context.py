"""Compare frozen models on identical pixels with full-frame versus cropped context."""

import argparse
from pathlib import Path

import numpy as np
import torch

from fusion3d.config import load_config
from fusion3d.data.prepare import sha256, write_json
from fusion3d.storage import load_store
from fusion3d.training.engine import make_dataset, move_batch, predict
from fusion3d.training.evaluation import load_model
from fusion3d.training.metrics import DepthMetrics
from fusion3d.training.runtime import seed_everything


def crop_batch(batch, region):
    return {
        key: value[..., region[0], region[1]] if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


@torch.inference_mode()
def diagnose(config, output, limit=24):
    output = Path(output)
    if output.exists() or limit < 1:
        raise ValueError("Use a new output and a positive sample limit")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(config.seed, config.threads)
    models, hashes = {}, {}
    for variant in ("rgb", "m1", "m0"):
        checkpoint = Path(config.output) / variant / "best.pt"
        model, saved, identity = load_model(checkpoint, device)
        if saved.fingerprint() != config.fingerprint():
            raise ValueError("Checkpoint configuration differs")
        if identity["manifest_sha256"] != sha256(config.manifest):
            raise ValueError("Manifest differs from the checkpoint")
        models[variant] = model
        hashes[variant] = sha256(checkpoint)
    results, frames = {}, {}
    for split in ("fit", "dev"):
        dataset = make_dataset(config, split)
        dataset.crop, dataset.augment = None, False
        indices = np.unique(np.linspace(0, len(dataset) - 1, min(limit, len(dataset)), dtype=int))
        accumulators = {
            name: {
                case: DepthMetrics()
                for case in (
                    "full",
                    "center_from_full",
                    "center_from_crop",
                    "interior_from_full",
                    "interior_from_crop",
                )
            }
            for name in models
        }
        changes = {name: [0.0, 0] for name in models}
        frames[split] = []
        for index in indices:
            sample = dataset[int(index)]
            batch = {
                key: value[None] if isinstance(value, torch.Tensor) else [value]
                for key, value in sample.items()
            }
            batch = move_batch(batch, device)
            height, width = batch["target"].shape[-2:]
            h, w = config.crop
            top, left = ((height - h) // 16) * 8, ((width - w) // 16) * 8
            region = (slice(top, top + h), slice(left, left + w))
            cropped = crop_batch(batch, region)
            interior = cropped["held"].clone()
            interior[..., :32, :] = False
            interior[..., -32:, :] = False
            interior[..., :, :32] = False
            interior[..., :, -32:] = False
            for name, model in models.items():
                full = predict(model, batch)
                center = full[..., region[0], region[1]]
                small = predict(model, cropped)
                acc = accumulators[name]
                acc["full"].update(full, batch["target"], batch["held"])
                for case, prediction in (("from_full", center), ("from_crop", small)):
                    acc[f"center_{case}"].update(prediction, cropped["target"], cropped["held"])
                    acc[f"interior_{case}"].update(prediction, cropped["target"], interior)
                changes[name][0] += float(
                    (center - small).abs()[cropped["held"]].double().sum() * 80
                )
                changes[name][1] += int(cropped["held"].sum())
            frames[split].append(
                {"id": sample["id"], "top": top, "left": left, "height": h, "width": w}
            )
            print(f"Context diagnostics: {split} {len(frames[split])}/{len(indices)}", flush=True)
        results[split] = {
            name: {case: acc.result() for case, acc in values.items()}
            for name, values in accumulators.items()
        }
        for name in models:
            results[split][name]["center_prediction_change_m"] = float(np.divide(*changes[name]))
    report = {
        "metrics": results,
        "frames": frames,
        "checkpoints": hashes,
        "manifest_sha256": sha256(config.manifest),
        "test_used": False,
        "assumptions": [
            "Fixed eval-mode checkpoints; no training or augmentation",
            "Evenly spaced fit/dev samples; this is a diagnostic subset, not final evaluation",
            "Full/crop comparison uses identical pixels and masks; "
            "crop offsets align to pooling stride",
            "Interior removes a 32-pixel boundary; crop size equals the training crop",
            "Fit/dev full-frame results are descriptive and are from different drives",
        ],
    }
    output.mkdir(parents=True)
    write_json(output / "context.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/kitti-multiscale.toml")
    parser.add_argument("--storage-config", default="configs/huggingface.toml")
    parser.add_argument("--output", default="outputs/kitti-multiscale-context")
    parser.add_argument("--limit", type=int, default=24)
    args = parser.parse_args()
    config = load_config(args.config)
    store = load_store(args.storage_config)
    for variant in ("rgb", "m1", "m0"):
        run = Path(config.output) / variant
        if not run.exists():
            store.restore(run)
    diagnose(config, args.output, args.limit)
