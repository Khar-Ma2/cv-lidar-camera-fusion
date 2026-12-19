"""Reprojection artifacts for a human review of KITTI calibration and image crop."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from fusion3d.data.dataset import load_manifest
from fusion3d.data.prepare import sha256, write_json
from fusion3d.geometry.camera import backproject, project
from fusion3d.geometry.kitti import lidar_to_depth, load_calibration, read_velodyne
from fusion3d.viz.ply import write_ply
from fusion3d.viz.render import save_overlay, save_views


def check_geometry(
    image_path,
    velo_path,
    camera_path,
    transform_path,
    output,
    *,
    camera="02",
    crop=(0, 0),
    size=None,
    manifest_path=None,
    frame_id=None,
):
    output = Path(output).resolve()
    paths = {
        "image": Path(image_path).resolve(),
        "velodyne": Path(velo_path).resolve(),
        "camera_calibration": Path(camera_path).resolve(),
        "lidar_calibration": Path(transform_path).resolve(),
    }
    if paths["image"].stem != paths["velodyne"].stem:
        raise ValueError("RGB and Velodyne files must have the same frame stem")
    with Image.open(image_path) as picture:
        raw = np.asarray(picture.convert("RGB"))
    left, top = crop
    width, height = size or (raw.shape[1] - left, raw.shape[0] - top)
    if min(left, top) < 0 or min(width, height) < 1:
        raise ValueError("Invalid image crop")
    if left + width > raw.shape[1] or top + height > raw.shape[0]:
        raise ValueError("Crop exceeds raw image size")
    rgb = raw[top : top + height, left : left + width]
    record = None
    if manifest_path is not None:
        manifest_path = Path(manifest_path).resolve()
        manifest = load_manifest(manifest_path, verify_files=True, verify_frame_ids={frame_id})
        matches = [item for item in manifest["frames"] if item["id"] == frame_id]
        if len(matches) != 1:
            raise ValueError("Choose one exact manifest frame ID")
        record = matches[0]
        if record.get("camera", "02") != camera:
            raise ValueError("Manifest and projection camera differ")
        with np.load(manifest_path.parent / record["file"], allow_pickle=False) as arrays:
            if not np.array_equal(arrays["image"], rgb):
                raise ValueError("Cropped raw RGB does not exactly match the prepared RGB")
    calib = load_calibration(camera_path, transform_path, camera, crop)
    points = read_velodyne(velo_path)
    sparse = lidar_to_depth(points, calib, rgb.shape[:2])
    valid = sparse > 0
    if not valid.any():
        raise ValueError("No LiDAR points project into the image")
    cloud = backproject(sparse, calib.K)
    uv, _ = project(cloud, calib.K)
    rows, columns = np.nonzero(valid)
    round_trip = np.linalg.norm(uv - np.column_stack([columns, rows]), axis=1)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "projected_depth.npy", sparse, allow_pickle=False)
    save_overlay(output / "overlay.png", rgb, sparse)
    write_ply(output / "cloud.ply", cloud, rgb[valid])
    save_views(output / "views.png", cloud, rgb[valid])
    sources = {name: {"path": str(path), "sha256": sha256(path)} for name, path in paths.items()}
    report = {
        "version": 1,
        "status": "needs_human_review",
        "sources": sources,
        "frame_id": frame_id,
        "frame_file_sha256": record["sha256"] if record else None,
        "manifest_sha256": sha256(manifest_path) if manifest_path is not None else None,
        "camera": camera,
        "crop": [left, top, width, height],
        "K": calib.K.tolist(),
        "image_shape": list(rgb.shape[:2]),
        "input_points": len(points),
        "visible_pixels": int(valid.sum()),
        "depth_definition": "selected rectified camera Z",
        "pixel_round_trip_max": float(round_trip.max()),
        "raw_rgb_matches_manifest": record is not None,
        "artifacts": [
            {"file": name, "sha256": sha256(output / name)}
            for name in ("overlay.png", "cloud.ply", "views.png", "projected_depth.npy")
        ],
    }
    write_json(output / "reprojection.json", report)
    return report


def validate_geometry_report(manifest_path, report_path):
    """Validate evidence for a preview; this does not record a human calibration review."""
    manifest_path, report_path = Path(manifest_path).resolve(), Path(report_path).resolve()
    report = json.loads(report_path.read_text())
    if report.get("version") != 1 or not report.get("raw_rgb_matches_manifest"):
        raise ValueError("Report must verify raw RGB against a prepared frame")
    if report.get("manifest_sha256") not in (None, sha256(manifest_path)):
        raise ValueError("Geometry report refers to a different manifest")
    manifest = load_manifest(
        manifest_path, verify_files=True, verify_frame_ids={report["frame_id"]}
    )
    matches = [item for item in manifest["frames"] if item["id"] == report["frame_id"]]
    if len(matches) != 1 or matches[0]["sha256"] != report["frame_file_sha256"]:
        raise ValueError("Geometry report does not refer to the current frame")
    record = matches[0]
    if (
        record.get("K") is None
        or record.get("camera") != report["camera"]
        or not np.allclose(record["K"], report["K"], atol=1e-8, rtol=0)
    ):
        raise ValueError("Reported camera or K differs from the prepared frame")
    for artifact in report["artifacts"]:
        path = (report_path.parent / artifact["file"]).resolve()
        if not path.is_relative_to(report_path.parent) or sha256(path) != artifact["sha256"]:
            raise ValueError("Geometry artifact changed after checking")
    for source in report["sources"].values():
        if sha256(source["path"]) != source["sha256"]:
            raise ValueError("Geometry source changed after checking")
    with np.load(manifest_path.parent / record["file"], allow_pickle=False) as sample:
        if list(sample["target"].shape) != report["image_shape"]:
            raise ValueError("Geometry report and prepared image dimensions differ")
    return record, report


def record_calibration_review(manifest_path, report_path, review_note, output):
    """Record the review beside its evidence, preserving the checkpoint's manifest identity."""
    if not review_note.strip():
        raise ValueError("A review note is required")
    output, report_path = Path(output).resolve(), Path(report_path).resolve()
    if output.exists() or output.parent != report_path.parent:
        raise ValueError("Use a new review file beside the geometry report")
    record, _ = validate_geometry_report(manifest_path, report_path)
    write_json(
        output,
        {
            "version": 1,
            "status": "human_review_recorded",
            "note": review_note,
            "manifest_sha256": sha256(manifest_path),
            "frame_id": record["id"],
            "frame_file_sha256": record["sha256"],
            "report": report_path.name,
            "report_sha256": sha256(report_path),
        },
    )


def reviewed_record(manifest_path, record, review_path):
    review_path = Path(review_path).resolve()
    review = json.loads(review_path.read_text())
    if (
        review.get("version") != 1
        or review.get("status") != "human_review_recorded"
        or not isinstance(review.get("note"), str)
        or not review["note"].strip()
    ):
        raise ValueError("Calibration review must contain an explicit review note")
    if (
        review["manifest_sha256"] != sha256(manifest_path)
        or review["frame_id"] != record["id"]
        or review["frame_file_sha256"] != record["sha256"]
    ):
        raise ValueError("Calibration review does not refer to this frame and manifest")
    report_path = (review_path.parent / review["report"]).resolve()
    if report_path.parent != review_path.parent or sha256(report_path) != review["report_sha256"]:
        raise ValueError("Calibration report changed after review")
    validate_geometry_report(manifest_path, report_path)
    return record | {
        "calibration_verified": True,
        "external_calibration_review_sha256": sha256(review_path),
    }


def accept_calibration(manifest_path, report_path, review_note):
    """Record an explicit human review; projection artifacts alone do not confirm calibration."""
    if not review_note.strip():
        raise ValueError("A review note is required")
    manifest_path, report_path = Path(manifest_path).resolve(), Path(report_path).resolve()
    if not report_path.is_relative_to(manifest_path.parent):
        raise ValueError(
            "Keep the geometry report inside the prepared-data directory for portability"
        )
    report = json.loads(report_path.read_text())
    if report.get("version") != 1 or not report.get("raw_rgb_matches_manifest"):
        raise ValueError("Report must verify raw RGB against a prepared frame")
    for artifact in report["artifacts"]:
        if sha256(report_path.parent / artifact["file"]) != artifact["sha256"]:
            raise ValueError("Geometry artifact changed after checking")
    for source in report["sources"].values():
        if sha256(source["path"]) != source["sha256"]:
            raise ValueError("Geometry source changed after checking")
    manifest = load_manifest(manifest_path, verify_files=True)
    matches = [item for item in manifest["frames"] if item["id"] == report["frame_id"]]
    if len(matches) != 1 or matches[0]["sha256"] != report["frame_file_sha256"]:
        raise ValueError("Report does not refer to the current frame")
    frame = matches[0]
    frame["K"] = report["K"]
    frame["calibration_verified"] = True
    frame["calibration_review"] = {
        "report": str(report_path.relative_to(manifest_path.parent)),
        "sha256": sha256(report_path),
        "note": review_note,
    }
    write_json(manifest_path, manifest)


def evidence_template(manifest_path, output):
    output = Path(output)
    if output.exists():
        raise ValueError("Evidence output already exists")
    write_json(
        output,
        {
            "manifest_sha256": sha256(manifest_path),
            "depth_origin": "",
            "depth_units": "",
            "camera_z": "",
            "rgb_alignment": "",
            "calibration": "",
            "crop": "",
            "sc_k": "",
            "artifacts": [],
        },
    )
