"""Restore published checkpoints, rebuild identical data, and resume the original pair."""

import subprocess
import sys
from pathlib import Path

import torch

from fusion3d.config import load_config
from fusion3d.data.kitti_selection import prepare_from_config
from fusion3d.data.prepare import sha256, write_json
from fusion3d.data.restore import reconcile_manifest
from fusion3d.storage import load_store
from fusion3d.training.runtime import code_digest, require_cuda


def main():
    require_cuda()
    config = load_config("configs/kitti-large-finetune.toml")
    store = load_store("configs/huggingface.toml")
    source = Path(config.init_checkpoint)
    if not source.exists():
        store.restore(source.parent)
    recovered = {}
    for variant in ("m1", "m0"):
        run = Path(config.output) / variant
        remote = f"{store.prefix}/{run.parent.name}/{variant}/last.pt"
        if not run.exists() and store.api.file_exists(store.repo_id, remote, repo_type="model"):
            store.restore(run)
        last = run / "last.pt"
        if not last.exists():
            print(
                f"{variant}: no published checkpoint; will start after the resumed control",
                flush=True,
            )
            continue
        checkpoint = torch.load(last, map_location="cpu", weights_only=False)
        identity = checkpoint["identity"]
        expected = {
            "config_sha256": config.fingerprint(),
            "code_sha256": code_digest(),
            "variant": variant,
            "init_checkpoint_sha256": sha256(source),
        }
        if any(identity.get(key) != value for key, value in expected.items()):
            raise ValueError(
                "Published checkpoint does not match the original training source/config"
            )
        recovered[variant] = {
            "checkpoint_sha256": sha256(last),
            "epoch": checkpoint["epoch"],
            "next_batch": checkpoint["next_batch"],
            "manifest_sha256": identity["manifest_sha256"],
        }
        print(
            f"{variant}: recovered epoch {checkpoint['epoch']}, "
            f"next batch {checkpoint['next_batch']}",
            flush=True,
        )
    output = Path("outputs/kitti-large-recovery")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "checkpoints.json", recovered)
    reference = Path(config.init_manifest)
    if not reference.exists():
        prepare_from_config("configs/kitti-selection-source.toml")
    reconcile_manifest(reference, source.parent / "manifest.json")
    subprocess.run([sys.executable, "-u", "scripts/prepare_large_kitti.py"], check=True)
    for variant in recovered:
        reconcile_manifest(config.manifest, Path(config.output) / variant / "manifest.json")
    print(
        "Identical fit/dev/test data restored; resuming original optimizer, scheduler and RNG",
        flush=True,
    )
    subprocess.run([sys.executable, "-u", "scripts/train_large_kitti.py"], check=True)


if __name__ == "__main__":
    main()
