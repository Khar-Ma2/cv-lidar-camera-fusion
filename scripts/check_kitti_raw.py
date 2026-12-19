"""Check one configured real KITTI frame using ranged ZIP reads, without changing the manifest."""

import argparse
import tomllib
import zipfile
from pathlib import Path

import numpy as np
from inspect_kitti_archives import RemoteZip

from fusion3d.data.dataset import load_manifest
from fusion3d.data.prepare import sha256, write_json
from fusion3d.geometry.checks import check_geometry
from fusion3d.geometry.kitti import read_calibration


def pixel_shift_diagnostics(projected, reference):
    rows = []
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            shifted = np.roll(projected, (dy, dx), axis=(0, 1))
            if dy > 0:
                shifted[:dy] = 0
            elif dy < 0:
                shifted[dy:] = 0
            if dx > 0:
                shifted[:, :dx] = 0
            elif dx < 0:
                shifted[:, dx:] = 0
            overlap = (shifted > 0) & (reference > 0)
            differences = np.abs(shifted[overlap].astype(np.float64) - reference[overlap])
            rows.append(
                {
                    "dx": dx,
                    "dy": dy,
                    "overlap": int(np.count_nonzero(overlap)),
                    "median_absolute_difference_m": float(np.median(differences))
                    if differences.size
                    else None,
                }
            )
    return sorted(rows, key=lambda row: row["overlap"], reverse=True)


def run_check(config):
    manifest_path = Path(config["manifest"])
    manifest = load_manifest(
        manifest_path, verify_files=True, verify_frame_ids={config["frame_id"]}
    )
    record = next(item for item in manifest["frames"] if item["id"] == config["frame_id"])
    if record["split"] != "fit":
        raise ValueError("Use a fit frame for the geometry demonstration")
    cache, output = Path(config["cache"]).resolve(), Path(config["output"])
    cache.mkdir(parents=True, exist_ok=True)
    paths, receipts = {}, []
    for source in config["archives"]:
        remote = RemoteZip(source["url"])
        with zipfile.ZipFile(remote) as archive:
            hashes = {}
            for role, member in source["members"].items():
                path = (cache / member).resolve()
                if not path.is_relative_to(cache):
                    raise ValueError("Archive member escapes the cache directory")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.read(member))
                paths[role] = path
                hashes[member] = sha256(path)
        receipts.append(
            {
                "url": source["url"],
                "etag": remote.etag,
                "archive_bytes": remote.size,
                "transferred_bytes": remote.transferred,
                "members_sha256": hashes,
            }
        )
    projection = read_calibration(paths["camera_calibration"])[
        f"P_rect_{record['camera']}"
    ].reshape(3, 4)
    expected = np.asarray(record["K"], dtype=np.float64)
    shift = projection[:2, 2] - expected[:2, 2]
    crop = np.rint(shift).astype(int)
    recovered = projection[:, :3].copy()
    recovered[:2, 2] -= crop
    if not np.allclose(recovered, expected, atol=1e-8, rtol=0):
        raise ValueError("Recorded K is not the integer crop of the raw calibration")
    with np.load(manifest_path.parent / record["file"], allow_pickle=False) as frame:
        height, width = frame["target"].shape
        official_sparse = frame["sparse"].copy()
    report = check_geometry(
        paths["image"],
        paths["velodyne"],
        paths["camera_calibration"],
        paths["lidar_calibration"],
        output,
        camera=record["camera"],
        crop=tuple(int(item) for item in crop),
        size=(width, height),
        manifest_path=manifest_path,
        frame_id=record["id"],
    )
    projected = np.load(output / "projected_depth.npy", allow_pickle=False)
    overlap = (projected > 0) & (official_sparse > 0)
    differences = np.abs(projected[overlap].astype(np.float64) - official_sparse[overlap])
    comparison = {
        "manifest_sha256": sha256(manifest_path),
        "recorded_K_matches_raw_crop": True,
        "crop_left_top": crop.tolist(),
        "overlapping_pixels": int(np.count_nonzero(overlap)),
        "projected_pixels": int(np.count_nonzero(projected > 0)),
        "official_sparse_pixels": int(np.count_nonzero(official_sparse > 0)),
        "overlap_median_absolute_depth_difference_m": float(np.median(differences))
        if differences.size
        else None,
        "status": "needs_human_review",
        "projection_matches_official_png_exactly": bool(np.array_equal(projected, official_sparse)),
        "pixel_shift_diagnostics": pixel_shift_diagnostics(projected, official_sparse),
        "sources": receipts,
    }
    write_json(output / "comparison.json", comparison)
    print("Raw RGB matches prepared frame:", report["raw_rgb_matches_manifest"])
    print("Geometry artifacts:", output)
    print("Human review is still required; training manifest was not changed")
    return output / "reprojection.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/kitti-raw-check.toml")
    args = parser.parse_args()
    with Path(args.config).open("rb") as stream:
        run_check(tomllib.load(stream))
