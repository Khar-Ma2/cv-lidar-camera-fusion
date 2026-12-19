"""Convert external data to portable per-frame arrays and a versioned manifest."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def import_real(index_path, destination):
    """Import matched official KITTI files from a reviewed JSON index.

    Images are uint8 RGB; depth PNGs use KITTI's uint16 metre * 256 encoding.
    The caller defines drive-disjoint splits and supplies provenance in the index.
    """
    index_path, destination = Path(index_path).resolve(), Path(destination)
    if (destination / "manifest.json").exists():
        raise ValueError("Destination already has a manifest")
    index = json.loads(index_path.read_text())
    if not index.get("provenance"):
        raise ValueError("Real-data index must document provenance")
    frames, ids = [], set()
    for item in index["frames"]:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", item["id"]) or item["id"] in ids:
            raise ValueError("Frame IDs must be unique and contain only letters, digits, _ or -")
        ids.add(item["id"])
        with Image.open(index_path.parent / item["image"]) as picture:
            rgb = np.asarray(picture.convert("RGB"))
        depths = {}
        for key in ("target", "sparse"):
            with Image.open(index_path.parent / item[key]) as picture:
                depth = np.asarray(picture)
            if depth.dtype != np.uint16 or depth.ndim != 2 or rgb.shape[:2] != depth.shape:
                raise ValueError(f"Expected aligned uint16 KITTI depth PNG: {item[key]}")
            depths[key] = depth.astype(np.float32) / 256
        relative = f"frames/{item['id']}.npz"
        output = destination / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, image=rgb, **depths)
        source_hashes = {
            key: sha256(index_path.parent / item[key]) for key in ("image", "target", "sparse")
        }
        frames.append(
            {key: item[key] for key in ("id", "drive", "split")}
            | {
                "file": relative,
                "sha256": sha256(output),
                "K": item.get("K"),
                "camera": item.get("camera", "02"),
                "source_sha256": source_hashes,
            }
        )
    manifest = {
        "version": 1,
        "kind": "real",
        "depth_scale": 80.0,
        "provenance": index["provenance"],
        "index_sha256": sha256(index_path),
        "frames": frames,
    }
    # Validate split structure before committing a usable manifest.
    from fusion3d.data.dataset import load_manifest

    temporary_manifest = destination / "pending.json"
    write_json(temporary_manifest, manifest)
    load_manifest(temporary_manifest, verify_files=True)
    temporary_manifest.replace(destination / "manifest.json")
    return manifest
