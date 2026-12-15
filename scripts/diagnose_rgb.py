"""Restore the fixed experiment, audit dev inputs, and measure RGB interventions."""

import argparse
from pathlib import Path

from fusion3d.config import load_config
from fusion3d.data.kitti_selection import prepare_from_config
from fusion3d.data.restore import reconcile_manifest
from fusion3d.storage import load_store
from fusion3d.training.diagnostics import diagnose_rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/kitti-development.toml")
    parser.add_argument("--source-config", default="configs/kitti-selection-source.toml")
    parser.add_argument("--storage-config", default="configs/huggingface.toml")
    parser.add_argument("--output", default="outputs/kitti-rgb-diagnostics")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    store = load_store(args.storage_config)
    runs = [Path(config.output) / variant for variant in ("m0", "m1")]
    for run in runs:
        if not run.exists():
            store.restore(run)
    if not Path(config.manifest).exists():
        prepare_from_config(args.source_config)
    for run in runs:
        reconcile_manifest(config.manifest, run / "manifest.json")
    diagnose_rgb(
        runs[0] / "best.pt", runs[1] / "best.pt", config.manifest, args.output, limit=args.limit
    )
    if args.publish:
        store.publish_diagnostics(Path(args.output))


if __name__ == "__main__":
    main()
