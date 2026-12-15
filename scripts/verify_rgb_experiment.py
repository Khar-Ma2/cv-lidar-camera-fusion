"""Audit a pinned public HF snapshot of the completed paired RGB experiment."""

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
from fusion3d.models.unet import DepthUNet


def verify(storage_config, experiment, output):
    with Path(storage_config).open("rb") as stream:
        repo_id = tomllib.load(stream)["repo_id"]
    revision = HfApi(token=False).model_info(repo_id).sha
    experiment_path = f"experiments/{experiment}"
    evaluation_path = f"evaluations/{experiment}-dev"
    filenames = {"best.pt", "last.pt", "config.json", "environment.json", "initialization.json"}
    filenames |= {"manifest.json", "metrics.csv"}
    patterns = [f"{experiment_path}/*", f"{evaluation_path}/metrics.json"]
    patterns += [
        f"runs/{experiment}/{variant}/{name}" for variant in ("m0", "m1") for name in filenames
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
    for variant in ("m0", "m1"):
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
        if identity["code_sha256"] != plan["code_sha256"]:
            raise ValueError("Training code digest differs from the plan")
        initial = json.loads((run / "initialization.json").read_text())
        if initial["source_checkpoint_sha256"] != plan["init_checkpoint_sha256"]:
            raise ValueError("Initialization differs from the declared source")
        if identity["init_checkpoint_sha256"] != initial["source_checkpoint_sha256"]:
            raise ValueError("Checkpoint initialization hash differs")
        expected_mode = "m1_to_m0_zero_rgb" if variant == "m0" else "same_variant"
        if initial["mode"] != expected_mode or initial["source_variant"] != "m1":
            raise ValueError("Unexpected initialization mode")
        if sha256(run / "best.pt") != evaluation["checkpoints"][variant.upper()]:
            raise ValueError("Evaluation used another checkpoint")
        mae = evaluation["metrics"][variant.upper()]["held"]["mae_m"]
        np.testing.assert_allclose(mae, float(rows[best]["dev_mae_m"]), rtol=1e-6)
        np.testing.assert_allclose(mae, result["scores_mae_m"][f"continued_{variant.upper()}"])
        model = DepthUNet(variant).eval()
        model.load_state_dict(checkpoint["model"], strict=True)
        with torch.inference_mode():
            image = torch.zeros(1, 3, 16, 24)
            sparse = torch.zeros(1, 1, 16, 24)
            prediction = model(image, sparse, torch.zeros_like(sparse))
        if prediction.shape != (1, 1, 16, 24) or not torch.isfinite(prediction).all():
            raise ValueError("Restored model failed a CPU forward check")
        variants[variant] = {
            "completed_epochs": len(rows),
            "best_additional_epoch": checkpoint["epoch"],
            "dev_mae_m": mae,
            "checkpoint_sha256": sha256(run / "best.pt"),
            "initialization_mode": initial["mode"],
            "elapsed_minutes": float(np.divide(float(rows[-1]["elapsed_seconds"]), 60)),
            "restored_forward_valid": True,
        }
    expected_winner = min(result["scores_mae_m"], key=result["scores_mae_m"].get)
    if result["lowest_dev_mae"] != expected_winner:
        raise ValueError("Winner differs from the lowest dev MAE")
    summary = {
        "repo_id": repo_id,
        "hf_revision": revision,
        "experiment": experiment,
        "manifest_sha256": plan["manifest_sha256"],
        "variants": variants,
        "lowest_dev_mae": expected_winner,
        "improvement_vs_original_percent": {
            name: float(
                np.multiply(
                    np.divide(
                        result["scores_mae_m"][f"original_{name}"]
                        - result["scores_mae_m"][f"continued_{name}"],
                        result["scores_mae_m"][f"original_{name}"],
                    ),
                    100,
                )
            )
            for name in ("M0", "M1")
        },
        "total_training_minutes": float(
            np.sum([item["elapsed_minutes"] for item in variants.values()])
        ),
        "camera_mae_reduction_percent": float(
            np.multiply(
                np.divide(
                    variants["m1"]["dev_mae_m"] - variants["m0"]["dev_mae_m"],
                    variants["m1"]["dev_mae_m"],
                ),
                100,
            )
        ),
        "script_sha256": sha256(__file__),
        "test_used": False,
    }
    write_json(output, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage-config", default="configs/huggingface.toml")
    parser.add_argument("--experiment", default="kitti-rgb-control")
    parser.add_argument("--output", default="outputs/kitti-rgb-control/publication-audit.json")
    args = parser.parse_args()
    verify(args.storage_config, args.experiment, args.output)
