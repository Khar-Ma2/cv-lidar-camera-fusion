"""Restore a completed experiment and evaluate its fixed best checkpoints, without training."""

import argparse
from pathlib import Path

import torch

from fusion3d.config import load_config
from fusion3d.data.kitti_selection import prepare_from_config
from fusion3d.data.restore import reconcile_manifest
from fusion3d.storage import load_store
from fusion3d.training.evaluation import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/kitti-development.toml")
    parser.add_argument("--source-config", default="configs/kitti-selection-source.toml")
    parser.add_argument("--storage-config", default="configs/huggingface.toml")
    parser.add_argument("--output", default="outputs/kitti-test")
    args = parser.parse_args()
    config = load_config(args.config)
    store = load_store(args.storage_config)
    torch.set_num_threads(config.threads)
    for variant in ("m0", "m1"):
        run = Path(config.output) / variant
        if not run.exists():
            store.restore(run)
        if not (run / "best.pt").is_file():
            raise ValueError(f"Missing best checkpoint: {run}")
    if not Path(config.manifest).exists():
        print("Preparing KITTI from the configured archive source", flush=True)
        prepare_from_config(args.source_config)
    for variant in ("m0", "m1"):
        reconcile_manifest(config.manifest, Path(config.output) / variant / "manifest.json")
    print("Evaluating fixed best checkpoints on test", flush=True)
    compare(
        Path(config.output) / "m0/best.pt",
        Path(config.output) / "m1/best.pt",
        "test",
        args.output,
        config.manifest,
    )
    print(f"Evaluation complete: {args.output}", flush=True)


if __name__ == "__main__":
    main()
