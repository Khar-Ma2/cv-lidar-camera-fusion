"""Manifest-backed RGB/depth samples shared by CPU and GPU runs."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

from fusion3d.data.prepare import sha256
from fusion3d.data.sampler import SparseSampler


def load_manifest(path, verify_files=False, *, verify_split=None, verify_frame_ids=None):
    if verify_split not in {None, "fit", "dev", "test"}:
        raise ValueError("Unknown file-verification split")
    selected_ids = None if verify_frame_ids is None else set(verify_frame_ids)
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    if manifest.get("version") != 1 or manifest.get("kind") not in {"d1", "real"}:
        raise ValueError("Expected manifest version=1, kind=d1 or real")
    if manifest.get("depth_scale") != 80.0:
        raise ValueError("Expected depth_scale=80.0 metres")
    ids, drives = set(), {}
    for frame in manifest["frames"]:
        if frame["id"] in ids:
            raise ValueError(f"Duplicate frame: {frame['id']}")
        ids.add(frame["id"])
        split = frame["split"]
        if split not in {"fit", "dev", "test"}:
            raise ValueError("Unknown split")
        if frame["drive"] in drives and drives[frame["drive"]] != split:
            raise ValueError("Drive leakage across splits")
        drives[frame["drive"]] = split
        file = (path.parent / frame["file"]).resolve()
        if not file.is_relative_to(path.parent):
            raise ValueError("Frame file must be inside the manifest directory")
        if (
            verify_files
            and (verify_split is None or split == verify_split)
            and (selected_ids is None or frame["id"] in selected_ids)
            and sha256(file) != frame["sha256"]
        ):
            raise ValueError(f"Checksum mismatch: {file}")
    if selected_ids is not None and not selected_ids <= ids:
        raise ValueError("Unknown frame requested for file verification")
    if not all(
        any(frame["split"] == split for frame in manifest["frames"])
        for split in ("fit", "dev", "test")
    ):
        raise ValueError("Every split must contain frames")
    return manifest


class DepthDataset(Dataset):
    def __init__(self, manifest, split, *, seed=0, crop=None, sampler=None, augment=False):
        self.path = Path(manifest).resolve()
        self.manifest = load_manifest(self.path)
        self.frames = [frame for frame in self.manifest["frames"] if frame["split"] == split]
        self.seed, self.epoch = seed, 0
        self.crop, self.augment = crop, augment
        self.sampler = sampler or SparseSampler()

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        frame = self.frames[index]
        identity_seed = int.from_bytes(hashlib.sha256(frame["id"].encode()).digest()[:8], "little")
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, identity_seed]))
        with np.load(self.path.parent / frame["file"], allow_pickle=False) as arrays:
            image = arrays["image"].copy()
            target = arrays["target"].astype(np.float32)
            sparse = (
                arrays["sparse"].astype(np.float32) if self.manifest["kind"] == "real" else None
            )
        if image.shape != (*target.shape, 3) or image.dtype != np.uint8 or target.ndim != 2:
            raise ValueError(f"Invalid RGB/target arrays: {frame['id']}")
        valid = np.isfinite(target) & (target > 0) & (target <= 80)
        target = np.where(valid, target, 0)
        if sparse is not None:
            if sparse.shape != target.shape:
                raise ValueError("Sparse and target shapes differ")
            sparse = np.where(np.isfinite(sparse) & (sparse > 0) & (sparse <= 80), sparse, 0)
        if self.crop:
            height, width = self.crop
            if target.shape[0] < height or target.shape[1] < width:
                raise ValueError("Crop exceeds image size")
            for _ in range(32):
                top = rng.integers(target.shape[0] - height + 1)
                left = rng.integers(target.shape[1] - width + 1)
                region = np.s_[top : top + height, left : left + width]
                if valid[region].any() and (sparse is None or (sparse[region] > 0).any()):
                    break
            else:
                raise ValueError(f"No valid target after 32 crop attempts: {frame['id']}")
            image, target, valid = image[region], target[region], valid[region]
            if sparse is not None:
                sparse = sparse[region]
        if not valid.any():
            raise ValueError(f"No valid target: {frame['id']}")
        if sparse is None:
            for _ in range(32):
                sparse = np.where(self.sampler(valid, rng), target, 0)
                if (sparse > 0).any():
                    break
            else:
                raise ValueError(f"No sparse input after 32 sampling attempts: {frame['id']}")
        if self.augment:
            if rng.random() < 0.5:
                image, target, valid, sparse = (
                    np.fliplr(a) for a in (image, target, valid, sparse)
                )
            picture = Image.fromarray(np.ascontiguousarray(image))
            picture = ImageEnhance.Brightness(picture).enhance(rng.uniform(0.8, 1.2))
            image = np.asarray(ImageEnhance.Contrast(picture).enhance(rng.uniform(0.8, 1.2)))
        mask_in = sparse > 0
        if not mask_in.any():
            raise ValueError(f"No sparse input: {frame['id']}")

        def tensor(array):
            return torch.from_numpy(np.ascontiguousarray(array))

        return {
            "image": tensor(image.transpose(2, 0, 1).astype(np.float32) / 255),
            "sparse": tensor(sparse[None] / 80),
            "target": tensor(target[None] / 80),
            "mask_in": tensor(mask_in[None].astype(np.float32)),
            "mask_t": tensor(valid[None]),
            "held": tensor((valid & ~mask_in)[None]),
            "id": frame["id"],
        }


def inspect_manifest(path):
    """Summarize pixel densities using the default evaluation sampling protocol."""
    from collections import Counter

    manifest = load_manifest(path, verify_files=True)
    densities = {}
    for split in ("fit", "dev", "test"):
        dataset = DepthDataset(path, split)
        pixels = valid = sparse = held = 0
        for index in range(len(dataset)):
            sample = dataset[index]
            pixels += sample["mask_t"].numel()
            valid += int(sample["mask_t"].sum())
            sparse += int(sample["mask_in"].sum())
            held += int(sample["held"].sum())
        densities[split] = {
            "valid_fraction": valid / pixels,
            "input_fraction": sparse / pixels,
            "input_target_fraction": sparse / valid if valid else None,
            "held_pixels": held,
        }
    return {
        "kind": manifest["kind"],
        "splits": dict(Counter(frame["split"] for frame in manifest["frames"])),
        "drives": dict(Counter(frame["drive"] for frame in manifest["frames"])),
        "densities": densities,
    }
