"""Завантаження сусідніх RGB/LiDAR-кадрів для демонстраційної послідовності."""

import argparse
import hashlib
import io
import json
import tomllib
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from fusion3d.data.sources import HttpRangeReader, dataset_url
from fusion3d.utils.files import sha256, write_json


def main():
    """Завантажити сусідні RGB/LiDAR-кадри за CLI та записати NPZ, K і походження послідовності."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/kitti-large-source.toml")
    parser.add_argument("--bundle", type=Path, default=Path("outputs/submission"))
    parser.add_argument("--output", type=Path, default=Path("data/demo-sequence"))
    parser.add_argument("--count", type=int, default=60)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "sequence.json").exists():
        raise ValueError("Sequence already exists")
    variables = tomllib.loads(Path(args.config).read_text())["source_env"]
    source = {name: dataset_url(variables[name]) for name in ("raw_template", "velodyne")}
    manifest = json.loads((args.bundle / "data/manifest.json").read_text())
    reference = manifest["frames"][0]
    drive = reference["drive"]
    date = drive[:10]
    urls = {
        "image": source["raw_template"].format(recording=drive.removesuffix("_sync"), drive=drive),
        "sparse": source["velodyne"],
    }
    readers = {name: HttpRangeReader(url) for name, url in urls.items()}
    archives = {name: zipfile.ZipFile(reader) for name, reader in readers.items()}
    lidar_prefix = f"train/{drive}/proj_depth/velodyne_raw/image_02/"
    available = {
        int(Path(name).stem)
        for name in archives["sparse"].namelist()
        if name.startswith(lidar_prefix) and name.endswith(".png")
    }
    start = next(
        number
        for number in sorted(available)
        if all(number + step in available for step in range(args.count))
    )
    timestamps = (
        archives["image"].read(f"{date}/{drive}/image_02/timestamps.txt").decode().splitlines()
    )
    records = []
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for number in range(start, start + args.count):
                names = {
                    "image": f"{date}/{drive}/image_02/data/{number:010d}.png",
                    "sparse": f"{lidar_prefix}{number:010d}.png",
                }
                pending = {
                    role: pool.submit(archives[role].read, name) for role, name in names.items()
                }
                values = {}
                raw_hashes = {}

                for role, task in pending.items():
                    payload = task.result()
                    raw_hashes[role] = hashlib.sha256(payload).hexdigest()
                    with Image.open(io.BytesIO(payload)) as image:
                        array = np.array(image.convert("RGB") if role == "image" else image)
                    left, top = (array.shape[1] - 1216) // 2, array.shape[0] - 352
                    cropped = array[top : top + 352, left : left + 1216]
                    values[role] = cropped if role == "image" else cropped.astype(np.float32) / 256
                path = args.output / f"{number:010d}.npz"
                np.savez_compressed(path, **values)
                records.append(
                    {
                        "id": f"{number:010d}",
                        "file": path.name,
                        "sha256": sha256(path),
                        "timestamp": timestamps[number],
                        "source_members": names,
                        "source_sha256": raw_hashes,
                    }
                )
                print(f"KITTI: {len(records)}/{args.count}, frame {number:010d}", flush=True)
    finally:
        for archive in archives.values():
            archive.close()
    write_json(
        args.output / "sequence.json",
        {
            "drive": drive,
            "split": "fit demonstration, not test evaluation",
            "K": reference["K"],
            "crop": [352, 1216],
            "sources": urls,
            "frames": records,
        },
    )


if __name__ == "__main__":
    main()
