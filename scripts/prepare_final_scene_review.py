"""Restore three fit frames and export final-weight 3D previews, without training."""

import hashlib
import io
import json
import tomllib
import zipfile
from pathlib import Path

import numpy as np
import torch
from check_kitti_raw import run_check
from inspect_kitti_archives import RemoteZip
from PIL import Image

from fusion3d.data.dataset import load_manifest
from fusion3d.data.prepare import sha256, write_json
from fusion3d.scene_comparison import preview_scenes


def main():
    torch.set_num_threads(2)
    audit = json.loads(Path("outputs/report-evidence/checkpoint-audit.json").read_text())
    snapshot = Path(audit["snapshot"])
    source_manifest = snapshot / "runs/kitti-large-finetune/m0/manifest.json"
    recorded = load_manifest(source_manifest)
    fit = [r for r in recorded["frames"] if r["split"] == "fit"]
    drive = fit[0]["drive"]
    group = [r for r in fit if r["drive"] == drive]
    chosen = [group[i] for i in (0, len(group) // 2, len(group) - 1)]
    manifest = Path("data/prepared-kitti-final-scenes/manifest.json")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    if manifest.exists() and sha256(manifest) != audit["manifest_sha256"]:
        raise ValueError("Review manifest differs; do not overwrite")
    if not manifest.exists():
        manifest.write_bytes(source_manifest.read_bytes())
    with Path("configs/kitti-large-source.toml").open("rb") as stream:
        sources = tomllib.load(stream)["sources"]
    date = drive[:10]
    raw_url = sources["raw_template"].format(recording=drive.removesuffix("_sync"), drive=drive)
    urls = {"image": raw_url, "target": sources["annotated"], "sparse": sources["velodyne"]}
    remote = {role: RemoteZip(url) for role, url in urls.items()}
    output = Path("outputs/final-scene-review")
    output.mkdir(parents=True, exist_ok=True)
    archives = {role: zipfile.ZipFile(reader) for role, reader in remote.items()}
    try:
        for frame in chosen:
            number = frame["id"].rsplit("_", 1)[-1]
            paths = {
                "image": f"{date}/{drive}/image_02/data/{number}.png",
                "target": f"train/{drive}/proj_depth/groundtruth/image_02/{number}.png",
                "sparse": f"train/{drive}/proj_depth/velodyne_raw/image_02/{number}.png",
            }
            arrays = {}
            for role, member in paths.items():
                payload = archives[role].read(member)
                if hashlib.sha256(payload).hexdigest() != frame["source_sha256"][role]:
                    raise ValueError(f"Source differs: {frame['id']} {role}")
                with Image.open(io.BytesIO(payload)) as image:
                    value = np.asarray(image.convert("RGB") if role == "image" else image)
                left, top = (value.shape[1] - 1216) // 2, value.shape[0] - 352
                value = value[top : top + 352, left : left + 1216]
                arrays[role] = value if role == "image" else value.astype(np.float32) / 256
            destination = manifest.parent / frame["file"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(destination, **arrays)
            if sha256(destination) != frame["sha256"]:
                raise ValueError("Prepared review frame differs from training")
            print("Verified fit frame:", frame["id"], flush=True)
    finally:
        for archive in archives.values():
            archive.close()
    checkpoints = {v: snapshot / f"runs/kitti-large-finetune/{v}/best.pt" for v in ("m0", "m1")}
    for variant, path in checkpoints.items():
        if sha256(path) != audit["variants"][variant]["best_sha256"]:
            raise ValueError("Final checkpoint differs")
    completed = []
    for frame in chosen:
        number = frame["id"].rsplit("_", 1)[-1]
        folder = output / number
        geometry = folder / "geometry"
        source = {
            "manifest": str(manifest),
            "frame_id": frame["id"],
            "cache": "data/kitti-final-scene-raw",
            "output": str(geometry),
            "archives": [
                {
                    "url": sources["calibration_template"].format(date=date),
                    "members": {
                        "camera_calibration": f"{date}/calib_cam_to_cam.txt",
                        "lidar_calibration": f"{date}/calib_velo_to_cam.txt",
                    },
                },
                {
                    "url": raw_url,
                    "members": {
                        "image": f"{date}/{drive}/image_02/data/{number}.png",
                        "velodyne": f"{date}/{drive}/velodyne_points/data/{number}.bin",
                    },
                },
            ],
        }
        write_json(folder / "source.json", source)
        run_check(source)
        scene = folder / "scene"
        if not scene.exists():
            preview_scenes(
                checkpoints["m0"],
                checkpoints["m1"],
                manifest,
                geometry / "reprojection.json",
                scene,
            )
        completed.append({"frame": frame["id"], "folder": str(folder)})
    write_json(
        output / "result.json",
        {
            "frames": completed,
            "checkpoints": {v: sha256(p) for v, p in checkpoints.items()},
            "manifest_sha256": sha256(manifest),
            "training_executed": False,
            "calibration_status": "needs_human_review",
            "metric_3d_accepted": False,
            "archive_reads": {
                role: {"url": urls[role], "bytes": r.transferred, "etag": r.etag}
                for role, r in remote.items()
            },
        },
    )
    print("Final model previews complete:", output, flush=True)


if __name__ == "__main__":
    main()
