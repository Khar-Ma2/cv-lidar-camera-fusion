"""Run a paired RGB experiment from one project M1 checkpoint, selecting only on dev."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from fusion3d.config import load_config
from fusion3d.data.dataset import load_manifest
from fusion3d.data.prepare import sha256, write_json
from fusion3d.storage import load_store
from fusion3d.training.engine import train
from fusion3d.training.evaluation import compare
from fusion3d.training.runtime import code_digest, require_cuda


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/kitti-rgb-control.toml")
    parser.add_argument("--diagnostics", default="outputs/kitti-rgb-diagnostics/diagnostics.json")
    parser.add_argument("--storage-config", default="configs/huggingface.toml")
    args = parser.parse_args()
    require_cuda()
    config = load_config(args.config)
    store = load_store(args.storage_config)
    diagnostic = json.loads(Path(args.diagnostics).read_text())
    manifest = load_manifest(config.manifest)
    dev_ids = {frame["id"] for frame in manifest["frames"] if frame["split"] == "dev"}
    if diagnostic["split"] != "dev" or {f["id"] for f in diagnostic["frames"]} != dev_ids:
        raise ValueError("Complete dev diagnostics required before training")
    if diagnostic["manifest_sha256"] != sha256(config.manifest):
        raise ValueError("Diagnostic manifest differs")
    if diagnostic["checkpoints"]["M1"] != sha256(config.init_checkpoint):
        raise ValueError("Initialization differs from the diagnosed M1 checkpoint")
    output = Path("outputs") / Path(config.output).name
    output.mkdir(parents=True, exist_ok=True)
    plan = {
        "config": config.to_dict(),
        "diagnostics_sha256": sha256(args.diagnostics),
        "init_checkpoint_sha256": sha256(config.init_checkpoint),
        "manifest_sha256": sha256(config.manifest),
        "code_sha256": code_digest(),
        "variants": ["m1", "m0"],
        "strategy": [
            "Both variants start from the same completed project M1 checkpoint",
            "M0 RGB kernels start at zero; depth kernels and all later weights are copied",
            "M1 receives the same additional epochs, data, seed and learning-rate schedule",
            "Fresh optimizer and scheduler; this is fine-tuning, not random initialization",
            "Architecture unchanged; test is not evaluated or used for selection",
            "Select best checkpoint by full-dev held-out MAE within each run",
            "Single seed and one dev drive; no significance or general superiority claim",
        ],
    }
    plan_path = output / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("Experiment plan changed; use a new output")
    write_json(plan_path, plan)
    store.publish_experiment(output)
    for variant in plan["variants"]:
        run = Path(config.output) / variant
        last = run / "last.pt"
        if last.exists():
            checkpoint = torch.load(last, map_location="cpu", weights_only=False)
            if checkpoint["epoch"] == config.epochs and checkpoint["next_batch"] == 0:
                print(f"Already completed: {variant}", flush=True)
                continue
        train(config, variant, resume=last if last.exists() else None, checkpoint_store=store)
        completed = torch.load(last, map_location="cpu", weights_only=False)
        if completed["epoch"] != config.epochs or completed["next_batch"]:
            raise RuntimeError(
                "Training stopped before completion; rerun the same command to resume"
            )
    evaluation = output.parent / f"{output.name}-dev"
    if not (evaluation / "metrics.json").exists():
        compare(
            Path(config.output) / "m0/best.pt",
            Path(config.output) / "m1/best.pt",
            "dev",
            evaluation,
            config.manifest,
        )
    metrics = json.loads((evaluation / "metrics.json").read_text())
    expected_checkpoints = {
        name.upper(): sha256(Path(config.output) / name / "best.pt") for name in ("m0", "m1")
    }
    if metrics["checkpoints"] != expected_checkpoints or metrics["split"] != "dev":
        raise ValueError("Saved evaluation does not refer to the current dev checkpoints")
    if metrics["manifest_sha256"] != sha256(config.manifest):
        raise ValueError("Saved evaluation manifest differs")
    store.publish_evaluation(evaluation)
    scores = {
        "original_M0": diagnostic["metrics"]["M0_original"]["held"]["mae_m"],
        "original_M1": diagnostic["metrics"]["M1"]["held"]["mae_m"],
        "continued_M0": metrics["metrics"]["M0"]["held"]["mae_m"],
        "continued_M1": metrics["metrics"]["M1"]["held"]["mae_m"],
    }
    selections = {}
    for variant in ("m0", "m1"):
        run = Path(config.output) / variant
        with (run / "metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        best = int(np.argmin([float(row["dev_mae_m"]) for row in rows]))
        checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        if checkpoint["epoch"] != int(rows[best]["epoch"]) + 1:
            raise ValueError("Checkpoint is not the dev minimum")
        np.testing.assert_allclose(
            metrics["metrics"][variant.upper()]["held"]["mae_m"],
            float(rows[best]["dev_mae_m"]),
            rtol=1e-6,
        )
        selections[variant] = {"best_additional_epoch": checkpoint["epoch"], "epochs": len(rows)}
    result = {
        "split": "dev",
        "scores_mae_m": scores,
        "lowest_dev_mae": min(scores, key=scores.get),
        "selection_audit": selections,
        "baseline_metrics_source_sha256": sha256(args.diagnostics),
        "evaluation_sha256": sha256(evaluation / "metrics.json"),
        "test_used": False,
    }
    write_json(output / "result.json", result)
    lines = [
        "# Paired RGB fine-tuning experiment",
        "",
        "| Candidate | Dev held MAE (m) |",
        "|---|---:|",
    ]
    lines += [f"| {name} | {score:.6f} |" for name, score in scores.items()]
    lines += ["", *plan["strategy"], ""]
    (output / "summary.md").write_text("\n".join(lines))
    store.publish_experiment(output)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
