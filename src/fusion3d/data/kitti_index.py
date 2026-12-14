"""Build an import index from extracted KITTI train/val trees and KITTI raw RGB."""

import json
import os
import re
from pathlib import Path

from fusion3d.data.prepare import sha256, write_json


def index_kitti(depth_root, raw_root, split_path, output, *, camera="02", limit_per_drive=None):
    depth_root, raw_root = Path(depth_root).resolve(), Path(raw_root).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Index output already exists")
    if camera not in {"02", "03"}:
        raise ValueError("Use colour camera 02 or 03")
    if limit_per_drive is not None and limit_per_drive < 1:
        raise ValueError("Frame limit must be positive")
    splits = json.loads(Path(split_path).read_text())
    if set(splits) != {"fit", "dev", "test"} or not all(splits.values()):
        raise ValueError("Split JSON must list nonempty fit/dev/test drive lists")
    assignments = {}
    for split, drives in splits.items():
        for drive in drives:
            if not re.fullmatch(r"\d{4}_\d{2}_\d{2}_drive_\d{4}_sync", drive):
                raise ValueError(f"Invalid KITTI drive: {drive}")
            if drive in assignments:
                raise ValueError(f"Duplicate drive across split assignments: {drive}")
            assignments[drive] = split
    records, counts, seen = [], dict.fromkeys(assignments, 0), set()
    pattern = f"**/proj_depth/groundtruth/image_{camera}/*.png"
    for target in sorted(depth_root.glob(pattern)):
        drive = target.parents[3].name
        if drive not in assignments:
            continue
        if limit_per_drive is not None and counts[drive] >= limit_per_drive:
            continue
        frame_id = f"{drive}_image_{camera}_{target.stem}"
        if frame_id in seen:
            raise ValueError(f"Duplicate KITTI target: {frame_id}")
        seen.add(frame_id)
        sparse = target.parents[2] / "velodyne_raw" / f"image_{camera}" / target.name
        date = drive[:10]
        image = raw_root / date / drive / f"image_{camera}" / "data" / target.name
        if not image.is_file() or not sparse.is_file():
            raise ValueError(f"Missing matched RGB or projected LiDAR: {frame_id}")
        record = {"id": frame_id, "drive": drive, "split": assignments[drive], "camera": camera}
        for key, path in (("image", image), ("sparse", sparse), ("target", target)):
            record[key] = os.path.relpath(path, output.parent)
        records.append(record)
        counts[drive] += 1
    missing = [drive for drive, count in counts.items() if not count]
    if missing:
        raise ValueError(f"No matched targets for assigned drives: {', '.join(missing)}")
    result = {
        "provenance": {
            "source": "KITTI depth completion train/val + raw synchronized RGB",
            "depth_root": str(depth_root),
            "raw_root": str(raw_root),
            "split_sha256": sha256(split_path),
            "counts_by_drive": counts,
        },
        "frames": records,
    }
    write_json(output, result)
    return result
