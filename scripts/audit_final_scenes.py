"""Verify final scene exports, source evidence and PLY serialization on CPU."""

import json
from pathlib import Path

import numpy as np

from fusion3d.data.prepare import sha256, write_json
from fusion3d.geometry.checks import validate_geometry_report
from fusion3d.viz.ply import read_ply


def main():
    root = Path("outputs/final-scene-review")
    result = json.loads((root / "result.json").read_text())
    manifest = Path("data/prepared-kitti-final-scenes/manifest.json")
    frames = []
    for item in result["frames"]:
        folder = Path(item["folder"])
        record, geometry = validate_geometry_report(manifest, folder / "geometry/reprojection.json")
        assert record["id"] == item["frame"]
        preview = json.loads((folder / "scene/preview.json").read_text())
        assert preview["checkpoints"] == result["checkpoints"]
        assert not preview["metric_3d_accepted"] and not result["metric_3d_accepted"]
        variants = {}
        with np.load(manifest.parent / record["file"], allow_pickle=False) as sample:
            target = sample["target"]
        upper_rows = target.shape[0] // 10
        upper_unobserved = target[:upper_rows] <= 0
        for variant in ("m0", "m1", "target"):
            run = folder / "scene" / variant
            points, colors = read_ply(run / "cloud.ply")
            supported, _ = read_ply(run / "cloud_supported.ply")
            assert np.isfinite(points).all() and points.shape == colors.shape
            assert len(points) > 0 and np.all((points[:, 2] >= 0.5) & (points[:, 2] <= 80))
            assert len(supported) == preview["common_support_pixels"]
            for name in ("views.png", "views_supported.png", "panel.png", "scene.json"):
                assert (run / name).is_file()
            upper_diagnostic = None
            if variant != "target":
                depth = np.load(run / "depth_pred.npy", allow_pickle=False)
                assert np.isfinite(depth).all() and np.all(depth >= 0)
                values = depth[:upper_rows][upper_unobserved]
                upper_diagnostic = {
                    "region": "upper H//10 rows without valid target; not a semantic sky mask",
                    "rows": upper_rows,
                    "pixels": int(values.size),
                    "median_predicted_depth_m": float(np.median(values)),
                    "standard_deviation_m": float(np.std(values)),
                }
            variants[variant] = {
                "unobserved_upper_band": upper_diagnostic,
                "points": len(points),
                "supported_points": len(supported),
                "ply_sha256": sha256(run / "cloud.ply"),
            }
        comparison = json.loads((folder / "geometry/comparison.json").read_text())
        frames.append(
            {
                "frame": record["id"],
                "K_verified": comparison["recorded_K_matches_raw_crop"],
                "raw_rgb_verified": geometry["raw_rgb_matches_manifest"],
                "round_trip_max_pixels": geometry["pixel_round_trip_max"],
                "raw_projection_exactly_matches_official_png": comparison[
                    "projection_matches_official_png_exactly"
                ],
                "overlap_median_depth_difference_m": comparison[
                    "overlap_median_absolute_depth_difference_m"
                ],
                "best_integer_pixel_shift": {
                    k: comparison["pixel_shift_diagnostics"][0][k] for k in ("dx", "dy")
                },
                "variants": variants,
                "comparison_sha256": sha256(folder / "scene/comparison.png"),
            }
        )
    assert len(frames) == 3 and all(f["K_verified"] and f["raw_rgb_verified"] for f in frames)
    output = {
        "frames": frames,
        "manifest_sha256": sha256(manifest),
        "checkpoints": result["checkpoints"],
        "training_executed": False,
        "visual_review": "Three supported-cloud comparisons inspected; no obvious global "
        "reflection or coordinate shift; distant surfaces are scattered; "
        "no clear visual RGB advantage; full dense export contains flat unsupported "
        "upper-image surfaces",
        "metric_3d_accepted": False,
        "limitation": "Static raw projection differs from official KITTI preprocessing; "
        "formal calibration acceptance remains pending",
    }
    write_json(root / "audit.json", output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
