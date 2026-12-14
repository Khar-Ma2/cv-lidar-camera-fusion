"""Compare explicit projection/raster conventions against one official KITTI sparse PNG."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from fusion3d.data.prepare import sha256, write_json
from fusion3d.geometry.camera import project
from fusion3d.geometry.kitti import load_calibration, read_calibration, read_velodyne


def diagnose(camera, transform, scan, reference, crop, output):
    with Image.open(reference) as image:
        depth = np.asarray(image).astype(np.float64) / 256
    calibration = load_calibration(camera, transform, "02", tuple(crop))
    points = read_velodyne(scan)
    camera_points = calibration.transform(points)
    uv, selected_z = project(camera_points, calibration.K)
    projection = read_calibration(camera)["P_rect_02"].reshape(3, 4)
    offset = np.linalg.solve(projection[:, :3], projection[:, 3])
    camera0_z = selected_z - offset[2]
    rows = []
    for rounding in ("nearest", "floor", "ceil"):
        rounded = {"nearest": np.floor(uv + 0.5), "floor": np.floor(uv), "ceil": np.ceil(uv)}[
            rounding
        ]
        valid = np.isfinite(rounded).all(axis=1) & (selected_z > 0)
        valid &= (rounded[:, 0] >= 0) & (rounded[:, 0] < depth.shape[1])
        valid &= (rounded[:, 1] >= 0) & (rounded[:, 1] < depth.shape[0])
        pixels = rounded[valid].astype(int)
        indices = pixels[:, 1] * depth.shape[1] + pixels[:, 0]
        for definition, values in (
            ("selected_camera_z", selected_z),
            ("rectified_camera0_z", camera0_z),
            ("velodyne_x", points[:, 0]),
        ):
            generated = np.full(depth.size, np.inf)
            np.minimum.at(generated, indices, values[valid])
            generated[~np.isfinite(generated)] = 0
            generated = generated.reshape(depth.shape)
            overlap = (depth > 0) & (generated > 0)
            differences = generated[overlap] - depth[overlap]
            rows.append(
                {
                    "rounding": rounding,
                    "depth_definition": definition,
                    "projected_pixels": int(np.count_nonzero(generated > 0)),
                    "overlap": int(np.count_nonzero(overlap)),
                    "overlap_fraction_of_reference": float(
                        np.divide(np.count_nonzero(overlap), np.count_nonzero(depth > 0))
                    ),
                    "median_signed_difference_m": float(np.median(differences)),
                    "median_absolute_difference_m": float(np.median(np.abs(differences))),
                    "within_one_png_step": int(np.count_nonzero(np.abs(differences) <= 1 / 256)),
                }
            )
    result = {
        "sources": {
            key: {"path": str(value), "sha256": sha256(value)}
            for key, value in {
                "camera": camera,
                "transform": transform,
                "scan": scan,
                "reference": reference,
            }.items()
        },
        "crop": list(crop),
        "reference_pixels": int(np.count_nonzero(depth > 0)),
        "variants": rows,
    }
    write_json(output, result)
    for row in rows:
        print(row)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--transform", required=True)
    parser.add_argument("--scan", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--crop", type=int, nargs=2, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    diagnose(args.camera, args.transform, args.scan, args.reference, args.crop, Path(args.output))
