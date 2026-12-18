"""Audit published larger-data checkpoints using CPU serialization and forward passes only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download

from fusion3d.config import Config
from fusion3d.data.prepare import sha256, write_json
from fusion3d.training.evaluation import load_model


def main():
    repo = "kharma1/cv-lidar-camera-fusion"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="9394f2702d5fd6046d3219954e457fe0457cec68")
    revision = parser.parse_args().revision
    experiment = "kitti-large-finetune"
    patterns = [
        f"experiments/{experiment}/*",
        f"evaluations/{experiment}-dev/*",
        "runs/kitti-sparse-residual/m1/best.pt",
        "runs/kitti-sparse-residual/m1/manifest.json",
    ]
    artifacts = (
        "best.pt",
        "last.pt",
        "config.json",
        "environment.json",
        "initialization.json",
        "manifest.json",
        "metrics.csv",
        "learning_curves.png",
    )
    patterns += [
        f"runs/{experiment}/{variant}/{name}" for variant in ("m0", "m1") for name in artifacts
    ]
    root = Path(snapshot_download(repo, revision=revision, allow_patterns=patterns, token=False))
    plan = json.loads((root / f"experiments/{experiment}/plan.json").read_text())
    result = json.loads((root / f"experiments/{experiment}/result.json").read_text())
    metric_path = root / f"evaluations/{experiment}-dev/metrics.json"
    evaluation = json.loads(metric_path.read_text())
    assert result["completed"] and not result["test_used"] and evaluation["split"] == "dev"
    assert sha256(metric_path) == result["evaluation_sha256"]
    assert result["checkpoints"] == evaluation["checkpoints"]
    source_path = root / "runs/kitti-sparse-residual/m1/best.pt"
    assert sha256(source_path) == plan["source_checkpoint_sha256"]
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    previous = json.loads((root / "runs/kitti-sparse-residual/m1/manifest.json").read_text())
    previous_held = {f["id"]: f for f in previous["frames"] if f["split"] != "fit"}
    torch.set_num_threads(2)
    variants = {}
    for variant in ("m0", "m1"):
        run = root / f"runs/{experiment}/{variant}"
        config_dict = json.loads((run / "config.json").read_text())
        assert config_dict == plan["config"]
        config = Config(**{**config_dict, "crop": tuple(config_dict["crop"])})
        manifest = json.loads((run / "manifest.json").read_text())
        assert sha256(run / "manifest.json") == plan["manifest_sha256"]
        held = {f["id"]: f for f in manifest["frames"] if f["split"] != "fit"}
        assert held == previous_held
        counts = {
            split: sum(f["split"] == split for f in manifest["frames"])
            for split in ("fit", "dev", "test")
        }
        assert counts == plan["counts"]
        drives = {
            split: {f["drive"] for f in manifest["frames"] if f["split"] == split}
            for split in counts
        }
        assert not (
            drives["fit"] & drives["dev"]
            or drives["fit"] & drives["test"]
            or drives["dev"] & drives["test"]
        )
        with (run / "metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert [int(r["epoch"]) for r in rows] == list(range(config.epochs))
        best_index = int(np.argmin([float(r["dev_mae_m"]) for r in rows]))
        best = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        last = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        assert (
            best["epoch"] == best_index + 1
            and last["epoch"] == config.epochs
            and last["next_batch"] == 0
        )
        assert best["identity"] == last["identity"]
        for key, value in {
            "variant": variant,
            "manifest_sha256": plan["manifest_sha256"],
            "config_sha256": config.fingerprint(),
            "code_sha256": plan["code_sha256"],
            "init_checkpoint_sha256": plan["source_checkpoint_sha256"],
        }.items():
            assert best["identity"][key] == value
        digest = sha256(run / "best.pt")
        assert digest == result["checkpoints"][variant.upper()]
        mae = evaluation["metrics"][variant.upper()]["held"]["mae_m"]
        np.testing.assert_allclose(mae, float(rows[best_index]["dev_mae_m"]), rtol=1e-6)
        np.testing.assert_allclose(mae, result["scores_mae_m"][variant.upper()], rtol=1e-10)
        assert any(
            not torch.equal(v, best["model"][k])
            for k, v in source["model"].items()
            if k.startswith("base.")
        )
        model, _, _ = load_model(run / "best.pt", torch.device("cpu"))
        with torch.inference_mode():
            torch.manual_seed(0)
            image = torch.rand(1, 3, 16, 24)
            sparse = torch.rand(1, 1, 16, 24) * 0.5
            mask = (torch.rand_like(sparse) > 0.8).float()
            sparse *= mask
            prediction = model(image, sparse, mask)
            assert (
                prediction.shape == (1, 1, 16, 24)
                and torch.isfinite(prediction).all()
                and (prediction >= 0).all()
            )
            if variant == "m1":
                torch.testing.assert_close(
                    prediction, model(image.flip(-1), sparse, mask), rtol=0, atol=0
                )
        count = sum(p.numel() for p in model.parameters())
        assert count == 628472 and all(p.requires_grad for p in model.parameters())
        variants[variant] = {
            "epochs": len(rows),
            "best_epoch": best["epoch"],
            "mae_m": mae,
            "rmse_m": evaluation["metrics"][variant.upper()]["held"]["rmse_m"],
            "best_sha256": digest,
            "last_sha256": sha256(run / "last.pt"),
            "parameters": count,
            "backbone_changed": True,
            "cpu_forward_valid": True,
            "engine_minutes": float(np.float64(rows[-1]["elapsed_seconds"]) / 60),
        }
    rgb, depth = np.array([variants[v]["mae_m"] for v in ("m0", "m1")])
    old = np.float64(result["scores_mae_m"]["previous/M0"])
    report = {
        "repo_id": repo,
        "revision": revision,
        "snapshot": str(root),
        "experiment": experiment,
        "counts": counts,
        "drives": {k: sorted(v) for k, v in drives.items()},
        "variants": variants,
        "manifest_sha256": plan["manifest_sha256"],
        "code_sha256": plan["code_sha256"],
        "evaluation_sha256": sha256(metric_path),
        "held_records_unchanged": True,
        "drive_splits_disjoint": True,
        "rgb_mae_advantage_mm": float((depth - rgb) * 1000),
        "rgb_mae_advantage_percent": float((depth - rgb) / depth * 100),
        "improvement_over_previous_rgb_percent": float((old - rgb) / old * 100),
        "local_training": False,
        "test_used": False,
        "limits": [
            "One seed and one dev drive; exploratory selection, no significance claim",
            "No new forward evaluation of real data locally; published metrics reconciled to logs",
        ],
    }
    output = Path("outputs/report-evidence")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "checkpoint-audit.json", report)
    print(
        json.dumps({k: v for k, v in report.items() if k not in {"snapshot", "drives"}}, indent=2)
    )


if __name__ == "__main__":
    main()
