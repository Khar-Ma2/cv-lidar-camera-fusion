"""Convert external data to portable per-frame arrays and a versioned manifest."""

import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

REPOSITORY = "WyettZ/kitti-raw-depth"
DEV_DRIVE = "2011_09_28_drive_0125_sync"
TEST_DRIVE = "2011_09_26_drive_0113_sync"
FIT_DRIVES = {
    "2011_09_26_drive_0027_sync",
    "2011_09_26_drive_0048_sync",
    "2011_09_28_drive_0117_sync",
    "2011_09_28_drive_0119_sync",
    "2011_09_28_drive_0135_sync",
    "2011_09_28_drive_0160_sync",
}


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


def download(destination, revision):
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    commit = api.dataset_info(REPOSITORY, revision=revision).sha
    destination = Path(destination)
    files = sorted(
        path
        for path in api.list_repo_files(REPOSITORY, repo_type="dataset", revision=commit)
        if path.startswith("default/") and path.endswith(".parquet")
    )
    if not files:
        raise ValueError("No default parquet shards in this revision")
    for path in files:
        hf_hub_download(
            REPOSITORY, path, repo_type="dataset", revision=commit, local_dir=destination
        )
    write_json(
        destination / "source.json", {"repository": REPOSITORY, "revision": commit, "files": files}
    )


def frame_identity(path):
    normalized = path.replace("\\", "/")
    match = re.search(
        r"(\d{4}_\d{2}_\d{2}_drive_\d{4}_sync)/(image_0[23])/data/(\d+)\.png$", normalized
    )
    if match is None:
        raise ValueError(f"Unrecognized KITTI frame path: {path}")
    drive, camera, frame = match.groups()
    if camera != "image_02":
        raise ValueError("D1 split is defined for image_02 only")
    return f"{drive}_{camera}_{frame}", drive


def prepare_d1(source, destination):
    source, destination = Path(source), Path(destination)
    if (destination / "manifest.json").exists():
        raise ValueError("Destination already has a manifest; use a new directory")
    shards = sorted(source.rglob("*.parquet"))
    if not shards:
        raise ValueError("No parquet shards found")
    records, seen, duplicates = [], {}, 0
    sources = [{"file": str(path.relative_to(source)), "sha256": sha256(path)} for path in shards]
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=1):
            row = batch.to_pylist()[0]
            frame_id, drive = frame_identity(row["path"])
            encoded = row["image"]
            if isinstance(encoded, dict):
                if encoded.get("bytes") is None:
                    raise ValueError("Parquet image must contain embedded bytes")
                encoded = encoded["bytes"]
            with Image.open(io.BytesIO(encoded)) as image:
                rgb = np.asarray(image.convert("RGB"))
            depth = np.asarray(row["depth"], dtype=np.float32)
            if rgb.shape[:2] != depth.shape or depth.ndim != 2:
                raise ValueError(f"RGB/depth shape mismatch: {frame_id}")
            fingerprint = hashlib.sha256(rgb.tobytes() + depth.tobytes()).hexdigest()
            if frame_id in seen:
                if seen[frame_id] != fingerprint:
                    raise ValueError(f"Conflicting duplicate frame: {frame_id}")
                duplicates += 1
                continue
            seen[frame_id] = fingerprint
            if drive not in FIT_DRIVES | {DEV_DRIVE, TEST_DRIVE}:
                raise ValueError(f"Unknown drive: {drive}")
            split = "dev" if drive == DEV_DRIVE else "test" if drive == TEST_DRIVE else "fit"
            relative = f"frames/{frame_id}.npz"
            output = destination / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(output, image=rgb, target=depth)
            records.append(
                {
                    "id": frame_id,
                    "drive": drive,
                    "split": split,
                    "file": relative,
                    "sha256": sha256(output),
                    "K": None,
                }
            )
    provenance = (
        json.loads((source / "source.json").read_text())
        if (source / "source.json").exists()
        else {}
    )
    manifest = {
        "version": 1,
        "kind": "d1",
        "depth_scale": 80.0,
        "sources": sources,
        "provenance": provenance,
        "duplicates_removed": duplicates,
        "frames": sorted(records, key=lambda item: item["id"]),
    }
    write_json(destination / "manifest.json", manifest)
    return manifest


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
