"""One matched RGB/depth pair on expanded fit data, retaining the earlier candidates."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from fusion3d.config import load_config
from fusion3d.data.dataset import load_manifest
from fusion3d.data.prepare import sha256, write_json
from fusion3d.models.multiscale import build_model
from fusion3d.storage import load_store
from fusion3d.training.engine import evaluate, make_dataset, train
from fusion3d.training.evaluation import compare, load_model
from fusion3d.training.initialization import initialize_from_checkpoint
from fusion3d.training.runtime import code_digest, require_cuda, seed_everything


@torch.inference_mode()
def initialization_audit(config, reference, device):
    sample = make_dataset(config, "dev")[0]
    inputs = tuple(sample[key].unsqueeze(0).to(device) for key in ("image", "sparse", "mask_in"))
    checks = []
    for variant in ("m1", "m0"):
        seed_everything(config.seed, config.threads)
        model = build_model(variant, config.architecture, train_backbone=config.train_backbone).to(
            device
        )
        initialize_from_checkpoint(
            model,
            config.init_checkpoint,
            sha256(config.manifest),
            transfer_manifest=config.init_manifest,
            target_manifest=config.manifest,
        )
        model.eval()
        for height, width in (config.crop, inputs[0].shape[-2:]):
            batch = tuple(value[..., :height, :width] for value in inputs)
            torch.testing.assert_close(model(*batch), reference(*batch), rtol=0, atol=0)
            checks.append({"variant": variant, "shape": [height, width], "max_difference": 0.0})
        checks[-1]["parameters"] = sum(p.numel() for p in model.parameters())
        checks[-1]["trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return checks


def main():
    device = require_cuda()
    config = load_config("configs/kitti-large-finetune.toml")
    store = load_store("configs/huggingface.toml")
    if (
        sha256(config.init_checkpoint)
        != "e79dd045906ccd97349cf14d63be0b4eba9b41a9a223b1a08e303615f95b82b3"
    ):
        raise ValueError("Expected the completed sparse depth-only control")
    manifest = load_manifest(config.manifest, verify_files=True)
    counts = {
        split: sum(frame["split"] == split for frame in manifest["frames"])
        for split in ("fit", "dev", "test")
    }
    if counts != {"fit": 5000, "dev": 203, "test": 251}:
        raise ValueError(f"Unexpected frame counts: {counts}")
    seed_everything(config.seed, config.threads)
    reference, _, _ = load_model(config.init_checkpoint, device)
    metrics = evaluate(reference, DataLoader(make_dataset(config, "dev"), batch_size=1), device)
    np.testing.assert_allclose(metrics["held"]["mae_m"], 0.3398497626941958, rtol=1e-6)
    output = Path("outputs/kitti-large-finetune")
    output.mkdir(parents=True, exist_ok=True)
    plan = {
        "config": config.to_dict(),
        "counts": counts,
        "source_checkpoint_sha256": sha256(config.init_checkpoint),
        "manifest_sha256": sha256(config.manifest),
        "code_sha256": code_digest(),
        "variants": ["m1", "m0"],
        "initialization_audit": initialization_audit(config, reference, device),
        "source_dev_mae_m": metrics["held"]["mae_m"],
        "previous_rgb_dev_mae_m": 0.33948547098820553,
        "protocol": [
            "Same sparse architecture and complete trainable backbone in both variants",
            "Same source M1 function, seed, epochs, crops, augmentations and fresh Adam",
            "Only M0 receives RGB; M1 always substitutes zeros",
            "Fit expands; dev/test records, files, masks and drives remain unchanged",
            "Select lowest complete dev held MAE; earlier checkpoints remain eligible",
            "One pair, one seed; no further automatic architecture iterations",
            "Expanded data and backbone unfreezing change together; effects are not isolated",
        ],
        "test_used": False,
    }
    plan_path = output / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("Plan changed; resume with the original source and configuration")
    write_json(plan_path, plan)
    store.publish_experiment(output)
    for variant in plan["variants"]:
        last = Path(config.output) / variant / "last.pt"
        if last.exists():
            saved = torch.load(last, map_location="cpu", weights_only=False)
            if saved["epoch"] == config.epochs and not saved["next_batch"]:
                if (
                    saved["identity"]["config_sha256"] != config.fingerprint()
                    or saved["identity"]["code_sha256"] != code_digest()
                ):
                    raise ValueError("Completed checkpoint source/config changed")
                continue
        train(config, variant, resume=last if last.exists() else None, checkpoint_store=store)
        saved = torch.load(last, map_location="cpu", weights_only=False)
        if saved["epoch"] != config.epochs or saved["next_batch"]:
            raise RuntimeError("Time limit or interruption; checkpoints saved, pair not completed")
    evaluation = Path("outputs/kitti-large-finetune-dev")
    if not (evaluation / "metrics.json").exists():
        compare(
            Path(config.output) / "m0/best.pt",
            Path(config.output) / "m1/best.pt",
            "dev",
            evaluation,
            config.manifest,
        )
    result = json.loads((evaluation / "metrics.json").read_text())
    if result["manifest_sha256"] != sha256(config.manifest):
        raise ValueError("Evaluation dataset differs")
    source = torch.load(config.init_checkpoint, map_location="cpu", weights_only=False)["model"]
    audits = {}
    for variant in ("m0", "m1"):
        directory = Path(config.output) / variant
        with (directory / "metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        best_epoch = int(np.argmin([float(row["dev_mae_m"]) for row in rows])) + 1
        best = torch.load(directory / "best.pt", map_location="cpu", weights_only=False)
        if len(rows) != config.epochs or best["epoch"] != best_epoch:
            raise ValueError("Checkpoint selection audit failed")
        if result["checkpoints"][variant.upper()] != sha256(directory / "best.pt"):
            raise ValueError("Evaluation checkpoint differs")
        np.testing.assert_allclose(
            result["metrics"][variant.upper()]["held"]["mae_m"],
            float(rows[best_epoch - 1]["dev_mae_m"]),
            rtol=1e-6,
        )
        changed = any(
            not torch.equal(value, best["model"][name])
            for name, value in source.items()
            if name.startswith("base.")
        )
        if config.train_backbone and not changed:
            raise ValueError("Backbone fine-tuning produced no parameter changes")
        audits[variant] = {
            "epochs": len(rows),
            "best_epoch": best_epoch,
            "backbone_changed": changed,
        }
    candidates = {
        "previous/M0": plan["previous_rgb_dev_mae_m"],
        "previous/M1": plan["source_dev_mae_m"],
    }
    candidates.update({name: result["metrics"][name]["held"]["mae_m"] for name in ("M0", "M1")})
    write_json(
        output / "result.json",
        {
            "completed": True,
            "test_used": False,
            "scores_mae_m": candidates,
            "selection_audit": audits,
            "lowest_dev_mae": min(candidates, key=candidates.get),
            "checkpoints": result["checkpoints"],
            "evaluation_sha256": sha256(evaluation / "metrics.json"),
        },
    )
    (output / "summary.md").write_text(
        (evaluation / "metrics.md").read_text() + "\n" + "\n".join(plan["protocol"])
    )
    store.publish_evaluation(evaluation)
    store.publish_experiment(output)
    print("Expanded-data pair completed; no additional automatic training", flush=True)


if __name__ == "__main__":
    main()
