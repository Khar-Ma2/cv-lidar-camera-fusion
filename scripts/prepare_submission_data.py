"""Collect the fixed model pair and three licensed KITTI frames for an offline demonstration."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from fusion3d.data.prepare import sha256, write_json
from fusion3d.viz.render import save_depth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/submission"))
    args = parser.parse_args()
    output = args.output.resolve()
    audit = json.loads(Path("outputs/report-evidence/checkpoint-audit.json").read_text())
    scenes = json.loads(Path("outputs/final-scene-review/result.json").read_text())
    source = Path("data/prepared-kitti-final-scenes")
    for name in ("data", "weights", "data/input", "report/evidence"):
        (output / name).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "manifest.json", output / "data/manifest.json")
    manifest = json.loads((source / "manifest.json").read_text())
    records = {frame["id"]: frame for frame in manifest["frames"]}
    for item in scenes["frames"]:
        frame = records[item["frame"]]
        path = output / "data" / frame["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / frame["file"], path)
        assert sha256(path) == frame["sha256"]
        with np.load(path, allow_pickle=False) as arrays:
            number = frame["id"].rsplit("_", 1)[-1]
            Image.fromarray(arrays["image"]).save(output / f"data/input/{number}-rgb.png")
            save_depth(
                output / f"data/input/{number}-lidar.png",
                arrays["sparse"],
                title="Sparse LiDAR (m)",
            )
    weights = {}
    for variant in ("m0", "m1"):
        source_weight = Path(audit["snapshot"]) / f"runs/kitti-large-finetune/{variant}/best.pt"
        destination = output / f"weights/{variant}-best.pt"
        shutil.copyfile(source_weight, destination)
        assert sha256(destination) == audit["variants"][variant]["best_sha256"]
        weights[variant] = {"file": f"weights/{variant}-best.pt", "sha256": sha256(destination)}
    write_json(
        output / "data/demo.json",
        {
            "frames": [item["frame"] for item in scenes["frames"]],
            "weights": weights,
            "manifest_sha256": audit["manifest_sha256"],
            "note": "Partial materialization of the original full manifest: three fit frames only",
            "dataset": "KITTI Depth Completion and KITTI Raw",
            "license": "CC BY-NC-SA 3.0",
        },
    )
    for name in (
        "checkpoint-audit.json",
        "math-checks.json",
        "results-checks.json",
        "test-checks.json",
        "layers.md",
        "test-table.md",
    ):
        shutil.copyfile(Path("outputs/report-evidence") / name, output / "report/evidence" / name)
    print(f"Prepared offline demo inputs and weights: {output}")


if __name__ == "__main__":
    main()
