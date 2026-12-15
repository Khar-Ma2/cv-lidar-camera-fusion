"""Train three modality controls from scratch and compare on the complete dev split."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from fusion3d.config import load_config
from fusion3d.data.prepare import sha256, write_json
from fusion3d.models.multiscale import build_model
from fusion3d.storage import load_store
from fusion3d.training.engine import train
from fusion3d.training.evaluation import evaluate_methods, load_model
from fusion3d.training.runtime import code_digest, require_cuda, seed_everything

VARIANTS = ("rgb", "m1", "m0")


def run(config, store):
    device = require_cuda()
    if config.architecture != "multiscale" or config.init_checkpoint or not config.development:
        raise ValueError("Expected a development multiscale experiment from random initialization")
    output = Path("outputs") / Path(config.output).name
    output.mkdir(parents=True, exist_ok=True)
    manifest_digest = sha256(config.manifest)
    plan = {
        "config": config.to_dict(),
        "manifest_sha256": manifest_digest,
        "code_sha256": code_digest(),
        "variants": list(VARIANTS),
        "parameters": {
            variant: sum(p.numel() for p in build_model(variant, config.architecture).parameters())
            for variant in VARIANTS
        },
        "protocol": [
            "All models start from random initialization; no pretrained weights",
            "RGB receives only RGB; M1 only sparse depth and validity; M0 receives both",
            "Same decoder and feature widths; M0 splits encoder width between modalities",
            "Parameter counts differ and are reported; this is not an exact capacity match",
            "Same fit/dev drives, seed, crops, augmentation, epochs and learning-rate schedule",
            "Choose each best checkpoint by full-dev held-pixel MAE; RMSE is secondary",
            "Evaluate all methods on identical held masks; RGB gets no mask as input",
            "No test evaluation: prior test was already observed; this remains development",
            "One seed and one dev drive do not establish general superiority",
        ],
        "sources": ["https://arxiv.org/abs/1908.01238", "https://arxiv.org/abs/2103.00783"],
    }
    plan_path = output / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("Experiment changed; use a new output directory")
    write_json(plan_path, plan)
    store.publish_experiment(output)
    for variant in VARIANTS:
        last = Path(config.output) / variant / "last.pt"
        if last.exists():
            checkpoint = torch.load(last, map_location="cpu", weights_only=False)
            expected = {
                "config_sha256": config.fingerprint(),
                "code_sha256": code_digest(),
                "manifest_sha256": manifest_digest,
                "variant": variant,
                "evidence_sha256": None,
            }
            if checkpoint["identity"] != expected:
                raise ValueError("Existing run does not belong to this experiment")
            if checkpoint["epoch"] == config.epochs and checkpoint["next_batch"] == 0:
                print(f"Already completed: {variant}", flush=True)
                continue
        train(config, variant, resume=last if last.exists() else None, checkpoint_store=store)
        completed = torch.load(last, map_location="cpu", weights_only=False)
        if completed["epoch"] != config.epochs or completed["next_batch"]:
            raise RuntimeError("Run stopped before completion; rerun unchanged to resume")
    paths = {v.upper(): Path(config.output) / v / "best.pt" for v in VARIANTS}
    digests = {name: sha256(path) for name, path in paths.items()}
    evaluation = output.parent / f"{output.name}-dev"
    if (evaluation / "metrics.json").exists():
        metrics = json.loads((evaluation / "metrics.json").read_text())
        if metrics.get("checkpoints") != digests or metrics["manifest_sha256"] != manifest_digest:
            raise ValueError("Saved evaluation belongs to different checkpoints or data")
    else:
        models = {}
        for name, path in paths.items():
            model, restored_config, identity = load_model(path, device)
            if restored_config.fingerprint() != config.fingerprint():
                raise ValueError("Checkpoint configuration differs")
            if identity["manifest_sha256"] != manifest_digest:
                raise ValueError("Checkpoint dataset differs")
            models[name] = model
        seed_everything(config.seed, config.threads)
        metrics = evaluate_methods(config, "dev", evaluation, models, device)
        metrics["checkpoints"] = digests
        write_json(evaluation / "metrics.json", metrics)
    if metrics["split"] != "dev":
        raise ValueError("Expected dev evaluation")
    selections = {}
    for variant in VARIANTS:
        directory = Path(config.output) / variant
        with (directory / "metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        best = int(np.argmin([float(row["dev_mae_m"]) for row in rows]))
        checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=False)
        if len(rows) != config.epochs or checkpoint["epoch"] != int(rows[best]["epoch"]) + 1:
            raise ValueError("Best checkpoint selection audit failed")
        np.testing.assert_allclose(
            metrics["metrics"][variant.upper()]["held"]["mae_m"],
            float(rows[best]["dev_mae_m"]),
            rtol=1e-6,
        )
        selections[variant] = {"best_epoch": checkpoint["epoch"], "epochs": len(rows)}
    scores = {name: metrics["metrics"][name]["held"]["mae_m"] for name in paths}
    fusion_beats_both = all(scores["M0"] < scores[name] for name in ("M1", "RGB"))
    result = {
        "split": "dev",
        "test_used": False,
        "scores_mae_m": scores,
        "fusion_beats_both_on_dev": fusion_beats_both,
        "selection_audit": selections,
        "checkpoints": digests,
        "evaluation_sha256": sha256(evaluation / "metrics.json"),
    }
    write_json(output / "result.json", result)
    lines = [
        "# Multiscale modality comparison (development)",
        "",
        (evaluation / "metrics.md").read_text(),
    ]
    lines += [f"Fusion has lower dev MAE than both controls: {fusion_beats_both}.", ""]
    lines += plan["protocol"]
    (output / "summary.md").write_text("\n\n".join(lines) + "\n")
    store.publish_evaluation(evaluation)
    store.publish_experiment(output)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/kitti-multiscale.toml")
    parser.add_argument("--storage-config", default="configs/huggingface.toml")
    args = parser.parse_args()
    run(load_config(args.config), load_store(args.storage_config))


if __name__ == "__main__":
    main()
