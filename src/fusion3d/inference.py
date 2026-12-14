"""Inference and target-depth exports use full, unaugmented manifest frames."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from fusion3d.config import Config
from fusion3d.data.dataset import DepthDataset, load_manifest
from fusion3d.data.prepare import sha256, write_json
from fusion3d.data.sampler import SparseSampler
from fusion3d.geometry.checks import reviewed_record
from fusion3d.training.evaluation import load_model
from fusion3d.viz.render import export_scene


def select_frame(manifest_path, split, frame, calibration_review=None):
    manifest = load_manifest(manifest_path, verify_files=True)
    records = [record for record in manifest["frames"] if record["split"] == split]
    try:
        index = int(frame)
    except ValueError:
        matches = [index for index, item in enumerate(records) if item["id"] == frame]
        if not matches:
            raise ValueError(f"Unknown frame ID in {split}: {frame}") from None
        index = matches[0]
    if index < 0 or index >= len(records):
        raise ValueError(f"Frame index outside {split}: {frame}")
    record = records[index]
    if calibration_review is not None:
        record = reviewed_record(manifest_path, record, calibration_review)
    if record.get("K") is None or not record.get("calibration_verified", False):
        raise ValueError("3D export requires confirmed per-frame K and calibration_verified=true")
    review = record.get("calibration_review")
    if review:
        report_path = Path(manifest_path).resolve().parent / review["report"]
        if sha256(report_path) != review["sha256"]:
            raise ValueError("Calibration report changed after review")
    return index, record


def full_sample(config, split, index):
    return DepthDataset(
        config.manifest,
        split,
        seed=config.seed,
        sampler=SparseSampler(config.sampler_mode, config.sampler_rows, config.sampler_probability),
    )[index]


def export_target(manifest, split, frame, output, calibration_review=None):
    index, record = select_frame(manifest, split, frame, calibration_review)
    config = Config(manifest=str(manifest), development=True)
    sample = full_sample(config, split, index)
    return write_scene(
        output,
        sample,
        sample["target"][0].numpy() * 80,
        record,
        {"source": "target", "manifest_sha256": sha256(manifest)},
    )


@torch.inference_mode()
def infer(checkpoint, split, frame, output, manifest=None, calibration_review=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config, identity = load_model(checkpoint, device)
    if manifest:
        config = replace(config, manifest=str(manifest))
    if sha256(config.manifest) != identity["manifest_sha256"]:
        raise ValueError("Manifest differs from the checkpoint")
    index, record = select_frame(config.manifest, split, frame, calibration_review)
    sample = full_sample(config, split, index)
    inputs = [sample[key][None].to(device) for key in ("image", "sparse", "mask_in")]
    depth = model(*inputs)[0, 0].cpu().numpy() * 80
    return write_scene(
        output,
        sample,
        depth,
        record,
        {
            "source": "prediction",
            "checkpoint_sha256": sha256(checkpoint),
            "manifest_sha256": identity["manifest_sha256"],
            "variant": model.variant,
            "development": config.development,
        },
    )


def write_scene(output, sample, depth, record, metadata):
    image = np.rint(sample["image"].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    count = export_scene(
        output,
        image,
        sample["sparse"][0].numpy() * 80,
        depth,
        sample["target"][0].numpy() * 80,
        record["K"],
    )
    write_json(
        Path(output) / "scene.json",
        metadata
        | {
            "frame": record["id"],
            "K": record["K"],
            "points": count,
            "calibration_review_sha256": record.get("external_calibration_review_sha256"),
        },
    )
    return count
