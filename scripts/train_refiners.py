"""At most two paired, dev-only architecture iterations with one frozen M1 backbone."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from fusion3d.config import load_config
from fusion3d.data.prepare import sha256, write_json
from fusion3d.data.restore import reconcile_manifest
from fusion3d.models.multiscale import build_model
from fusion3d.storage import load_store
from fusion3d.training.engine import evaluate, make_dataset, train
from fusion3d.training.evaluation import compare, load_model
from fusion3d.training.runtime import code_digest, require_cuda, seed_everything


def iteration(config, store, baseline_mae):
    output = Path("outputs") / Path(config.output).name
    output.mkdir(parents=True, exist_ok=True)
    plan = {
        "config": config.to_dict(),
        "manifest_sha256": sha256(config.manifest),
        "code_sha256": code_digest(),
        "init_checkpoint_sha256": sha256(config.init_checkpoint),
        "variants": ["m1", "m0"],
        "baseline_dev_mae_m": baseline_mae,
        "parameters": {},
        "protocol": [
            "Same frozen project multiscale M1 in both models; no backbone updates",
            "Same corrector graph, parameter counts, seed and initialization in both variants",
            "Initialization provenance is saved; later experiments may warm start the corrector",
            "M0 receives RGB; M1 receives constant zero RGB; neither receives target as input",
            "Both variants initially equal their declared initialization reference",
            "Train only corrector on fit, select best by complete dev held MAE",
            "Initialization reference is eligible: refinement may not improve dev",
            "Same epochs, crops, augmentation, optimizer and cosine schedule",
            "One seed and one dev drive; no test evaluation or significance claim",
        ],
        "sources": [
            "https://arxiv.org/abs/2106.02994",
            "https://github.com/anglixjtu/msg_chn_wacv20",
            "https://www.microsoft.com/en-us/research/publication/joint-bilateral-upsampling/",
        ],
    }
    for variant in plan["variants"]:
        model = build_model(variant, config.architecture)
        plan["parameters"][variant] = {
            "total": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        }
    assert plan["parameters"]["m0"] == plan["parameters"]["m1"]
    path = output / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Plan changed; use a new experiment name")
    write_json(path, plan)
    store.publish_experiment(output)
    for variant in plan["variants"]:
        last = Path(config.output) / variant / "last.pt"
        if last.exists():
            checkpoint = torch.load(last, map_location="cpu", weights_only=False)
            identity = checkpoint["identity"]
            for key, value in (
                ("config_sha256", config.fingerprint()),
                ("code_sha256", code_digest()),
                ("variant", variant),
                ("manifest_sha256", sha256(config.manifest)),
                ("init_checkpoint_sha256", sha256(config.init_checkpoint)),
            ):
                if identity[key] != value:
                    raise ValueError(f"Existing checkpoint identity differs: {key}")
            if checkpoint["epoch"] == config.epochs and not checkpoint["next_batch"]:
                continue
        train(config, variant, resume=last if last.exists() else None, checkpoint_store=store)
        completed = torch.load(last, map_location="cpu", weights_only=False)
        if completed["epoch"] != config.epochs or completed["next_batch"]:
            raise RuntimeError("Training stopped early; resume unchanged before another iteration")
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
    expected = {v.upper(): sha256(Path(config.output) / v / "best.pt") for v in ("m0", "m1")}
    if metrics["checkpoints"] != expected or metrics["manifest_sha256"] != sha256(config.manifest):
        raise ValueError("Evaluation refers to different checkpoints/data")
    selections = {}
    source = torch.load(config.init_checkpoint, map_location="cpu", weights_only=False)
    base_state = source["model"]
    if any(name.startswith("base.") for name in base_state):
        base_state = {
            name.removeprefix("base."): value
            for name, value in base_state.items()
            if name.startswith("base.")
        }
    for variant in ("m0", "m1"):
        directory = Path(config.output) / variant
        with (directory / "metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        best = int(np.argmin([float(row["dev_mae_m"]) for row in rows]))
        checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=False)
        last = torch.load(directory / "last.pt", map_location="cpu", weights_only=False)
        if len(rows) != config.epochs or checkpoint["epoch"] != best + 1:
            raise ValueError("Best epoch audit failed")
        for name, value in base_state.items():
            if not torch.equal(value, checkpoint["model"][f"base.{name}"]):
                raise ValueError("Best backbone changed")
            if not torch.equal(value, last["model"][f"base.{name}"]):
                raise ValueError("Last backbone changed")
        np.testing.assert_allclose(
            metrics["metrics"][variant.upper()]["held"]["mae_m"],
            float(rows[best]["dev_mae_m"]),
            rtol=1e-6,
        )
        selections[variant] = {
            "best_epoch": checkpoint["epoch"],
            "epochs": len(rows),
            "backbone_unchanged": True,
        }
    scores = {name: metrics["metrics"][name]["held"]["mae_m"] for name in ("M0", "M1")}
    candidates = {"BASE": baseline_mae, **scores}
    result = {
        "split": "dev",
        "test_used": False,
        "scores_mae_m": candidates,
        "lowest_dev_mae": min(candidates, key=candidates.get),
        "rgb_beats_both_on_dev": scores["M0"] < min(scores["M1"], baseline_mae),
        "rgb_beats_both_by_one_percent": scores["M0"] < 0.99 * min(scores["M1"], baseline_mae),
        "selection_audit": selections,
        "checkpoints": expected,
        "evaluation_sha256": sha256(evaluation / "metrics.json"),
        "epoch_zero_baseline_eligible": True,
    }
    write_json(output / "result.json", result)
    (output / "summary.md").write_text(
        "# Frozen-backbone refinement (development)\n\n"
        + (evaluation / "metrics.md").read_text()
        + f"\nInitialization reference MAE: {baseline_mae:.6f} m.\n"
        + f"Lowest dev MAE including epoch zero: {result['lowest_dev_mae']}.\n"
        + "\n".join(plan["protocol"])
        + "\n"
    )
    store.publish_evaluation(evaluation)
    store.publish_experiment(output)
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage-config", default="configs/huggingface.toml")
    parser.add_argument("--max-iterations", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    device = require_cuda()
    store = load_store(args.storage_config)
    first = load_config("configs/kitti-residual.toml")
    reconcile_manifest(first.manifest, Path(first.init_checkpoint).parent / "manifest.json")
    if (
        sha256(first.init_checkpoint)
        != "5dc71950dc1094f3d7238cdcd16720e769851858ff36898f43733a88447f0e16"
    ):
        raise ValueError("Expected the audited project M1 backbone")
    seed_everything(first.seed, first.threads)
    base, _, _ = load_model(first.init_checkpoint, device)
    baseline = evaluate(base, DataLoader(make_dataset(first, "dev"), batch_size=1), device)
    baseline_mae = baseline["held"]["mae_m"]
    np.testing.assert_allclose(baseline_mae, 0.4321620524097697, rtol=1e-6)
    # Declare the conditional second iteration before observing the first result.
    campaign = Path("outputs/kitti-refinement-campaign")
    campaign.mkdir(parents=True, exist_ok=True)
    campaign_plan = {
        "max_iterations": args.max_iterations,
        "first": first.to_dict(),
        "second": load_config("configs/kitti-guided-residual.toml").to_dict(),
        "decision": (
            "Stop after iteration one if RGB beats its matched control and frozen M1 "
            "by at least one percent; otherwise run spatially guided correction"
        ),
        "test_used": False,
        "code_sha256": code_digest(),
    }
    plan_path = campaign / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != campaign_plan:
        raise ValueError("Campaign changed")
    write_json(plan_path, campaign_plan)
    store.publish_experiment(campaign)
    results = [iteration(first, store, baseline_mae)]
    if args.max_iterations == 2 and not results[0]["rgb_beats_both_by_one_percent"]:
        results.append(
            iteration(load_config("configs/kitti-guided-residual.toml"), store, baseline_mae)
        )
    candidates = {"BASE": baseline_mae}
    for index, result in enumerate(results, start=1):
        for name in ("M0", "M1"):
            candidates[f"iteration_{index}/{name}"] = result["scores_mae_m"][name]
    write_json(
        campaign / "result.json",
        {
            "iterations": results,
            "completed": True,
            "test_used": False,
            "scores_mae_m": candidates,
            "lowest_dev_mae": min(candidates, key=candidates.get),
            "selection_rule": "Smallest full-dev held MAE, including the unchanged original M1",
        },
    )
    store.publish_experiment(campaign)
    print("Refinement campaign completed; no further architecture iterations", flush=True)


if __name__ == "__main__":
    main()
