"""Render existing supported point clouds with shared limits, without rerunning inference."""

import argparse
import json
from pathlib import Path

import numpy as np

from fusion3d.scene_comparison import save_comparison
from fusion3d.viz.ply import read_ply


def render(run):
    run = Path(run)
    metadata = json.loads((run / "preview.json").read_text())
    clouds, colors = {}, None
    for name in ("m0", "m1", "target"):
        clouds[name], current = read_ply(run / name / "cloud_supported.ply")
        if len(current) != metadata["common_support_pixels"]:
            raise ValueError("Supported cloud point count differs from the preview")
        if colors is not None and not np.array_equal(colors, current):
            raise ValueError("Point cloud colors no longer refer to identical pixels")
        colors = current
    save_comparison(run / "comparison.png", clouds, colors)
    print("Rendered existing scene comparison:", run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    render(args.run)
