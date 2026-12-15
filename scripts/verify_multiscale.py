"""Audit a pinned public HF snapshot of the completed multiscale modality experiment."""

import argparse
import csv
import json
import tomllib
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import HfApi, snapshot_download

from fusion3d.config import Config
from fusion3d.data.prepare import sha256, write_json
from fusion3d.models.multiscale import build_model


def verify(storage_config, experiment, output):
    with Path(storage_config).open("rb") as stream:
        repo_id = tomllib.load(stream)["repo_id"]
    revision = HfApi(token=False).model_info(repo_id).sha
    experiment_path = f"experiments/{experiment}"
    evaluation_path = f"evaluations/{experiment}-dev"
    filenames = {"best.pt", "last.pt", "config.json", "environment.json"}
    filenames |= {"manifest.json", "metrics.csv"}
    patterns = [f"{experiment_path}/*", f"{evaluation_path}/metrics.json"]
    patterns += [
        f"runs/{experiment}/{variant}/{name}"
        for variant in ("rgb", "m1", "m0")
        for name in filenames
    ]
    root = Path(snapshot_download(repo_id, revision=revision, allow_patterns=patterns, token=False))
    plan = json.loads((root / experiment_path / "plan.json").read_text())
    result = json.loads((root / experiment_path / "result.json").read_text())
    evaluation = json.loads((root / evaluation_path / "metrics.json").read_text())
    if result["test_used"] or result["split"] != "dev" or evaluation["split"] != "dev":
        raise ValueError("Expected dev-only experiment")
    if sha256(root / evaluation_path / "metrics.json") != result["evaluation_sha256"]:
        raise ValueError("Evaluation report hash differs")
    torch.set_num_threads(2)
    variants = {}
    for variant in ("rgb", "m1", "m0"):
        run = root / "runs" / experiment / variant
        config = Config(**{**plan["config"], "crop": tuple(plan["config"]["crop"])})
        if json.loads((run / "config.json").read_text()) != plan["config"]:
            raise ValueError("Run config differs from the published plan")
        if sha256(run / "manifest.json") != plan["manifest_sha256"]:
            raise ValueError("Run manifest differs from the plan")
        with (run / "metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != config.epochs or [int(row["epoch"]) for row in rows] != list(
            range(config.epochs)
        ):
            raise ValueError("Training epochs are incomplete or duplicated")
        checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        last = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        best = int(np.argmin([float(row["dev_mae_m"]) for row in rows]))
        if checkpoint["epoch"] != best + 1 or last["epoch"] != config.epochs or last["next_batch"]:
            raise ValueError("Best or final epoch differs from the training log")
        identity = checkpoint["identity"]
        if identity != last["identity"] or identity["variant"] != variant:
            raise ValueError("Checkpoint identities differ")
        if identity["config_sha256"] != config.fingerprint():
            raise ValueError("Configuration fingerprint differs")
        if identity["manifest_sha256"] != plan["manifest_sha256"]:
            raise ValueError("Checkpoint manifest differs from the plan")
        if identity["code_sha256"] != plan["code_sha256"]:
            raise ValueError("Training code digest differs from the plan")
        if config.architecture != "multiscale" or config.init_checkpoint:
            raise ValueError("Expected random-initialized multiscale models")
        if "init_checkpoint_sha256" in identity:
            raise ValueError("Unexpected warm start")
        if sha256(run / "best.pt") != evaluation["checkpoints"][variant.upper()]:
            raise ValueError("Evaluation used another checkpoint")
        mae = evaluation["metrics"][variant.upper()]["held"]["mae_m"]
        np.testing.assert_allclose(mae, float(rows[best]["dev_mae_m"]), rtol=1e-6)
        np.testing.assert_allclose(mae, result["scores_mae_m"][variant.upper()])
        model = build_model(variant, config.architecture).eval()
        parameters = sum(p.numel() for p in model.parameters())
        if parameters != plan["parameters"][variant]:
            raise ValueError("Parameter count differs from the plan")
        model.load_state_dict(checkpoint["model"], strict=True)
        with torch.inference_mode():
            image = torch.zeros(1, 3, 16, 24)
            sparse = torch.zeros(1, 1, 16, 24)
            prediction = model(image, sparse, torch.zeros_like(sparse))
        if prediction.shape != (1, 1, 16, 24) or not torch.isfinite(prediction).all():
            raise ValueError("Restored model failed a CPU forward check")
        variants[variant] = {
            "completed_epochs": len(rows),
            "best_epoch": checkpoint["epoch"],
            "dev_mae_m": mae,
            "checkpoint_sha256": sha256(run / "best.pt"),
            "parameters": parameters,
            "elapsed_minutes": float(np.divide(float(rows[-1]["elapsed_seconds"]), 60)),
            "restored_forward_valid": True,
        }
    scores = result["scores_mae_m"]
    beats_both = all(scores["M0"] < scores[name] for name in ("M1", "RGB"))
    if result["fusion_beats_both_on_dev"] != beats_both:
        raise ValueError("Claim differs from the measured MAE")
    pixel_counts = {evaluation["metrics"][v.upper()]["held"]["pixels"] for v in variants}
    if len(pixel_counts) != 1:
        raise ValueError("Evaluation pixel counts differ")
    summary = {
        "repo_id": repo_id,
        "hf_revision": revision,
        "experiment": experiment,
        "manifest_sha256": plan["manifest_sha256"],
        "variants": variants,
        "fusion_beats_both_on_dev": beats_both,
        "fusion_mae_reduction_percent": {
            name: float(np.multiply(np.divide(scores[name] - scores["M0"], scores[name]), 100))
            for name in ("M1", "RGB")
        },
        "total_training_minutes": float(
            np.sum([item["elapsed_minutes"] for item in variants.values()])
        ),
        "script_sha256": sha256(__file__),
        "test_used": False,
        "limitation": "One seed, one dev drive, unequal parameter counts; no independent test",
    }
    write_json(output, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage-config", default="configs/huggingface.toml")
    parser.add_argument("--experiment", default="kitti-multiscale")
    parser.add_argument("--output", default="outputs/kitti-multiscale/publication-audit.json")
    args = parser.parse_args()
    verify(args.storage_config, args.experiment, args.output)
