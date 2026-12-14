"""Review previews from fixed checkpoints, without modifying calibration acceptance or data."""

import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from fusion3d.data.dataset import load_manifest
from fusion3d.data.prepare import sha256, write_json
from fusion3d.geometry.camera import backproject
from fusion3d.geometry.checks import validate_geometry_report
from fusion3d.inference import full_sample, write_scene
from fusion3d.training.evaluation import load_model
from fusion3d.training.runtime import environment, seed_everything
from fusion3d.viz.ply import read_ply, write_ply
from fusion3d.viz.render import save_views


@torch.inference_mode()
def preview_scenes(m0_path, m1_path, manifest, geometry_report, output):
    output = Path(output)
    if output.exists():
        raise ValueError("Scene preview output already exists; use a new directory")
    record, _ = validate_geometry_report(manifest, geometry_report)
    if record["split"] != "fit":
        raise ValueError("Use a fit frame for the review preview")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m0, config, identity = load_model(m0_path, device)
    m1, other_config, other_identity = load_model(m1_path, device)
    if m0.variant != "m0" or m1.variant != "m1":
        raise ValueError("Expected M0 and M1 checkpoints in that order")
    digest = sha256(manifest)
    if any(item["manifest_sha256"] != digest for item in (identity, other_identity)):
        raise ValueError("Scene manifest differs from the checkpoint")
    if config.to_dict() != other_config.to_dict():
        raise ValueError("Checkpoint configurations differ")
    config = replace(config, manifest=str(manifest))
    seed_everything(config.seed, config.threads)
    frames = [r for r in load_manifest(manifest)["frames"] if r["split"] == record["split"]]
    index = next(i for i, item in enumerate(frames) if item["id"] == record["id"])
    sample = full_sample(config, record["split"], index)
    inputs = [sample[key][None].to(device) for key in ("image", "sparse", "mask_in")]
    depths = {
        "m0": m0(*inputs)[0, 0].cpu().numpy() * 80,
        "m1": m1(*inputs)[0, 0].cpu().numpy() * 80,
        "target": sample["target"][0].numpy() * 80,
    }
    image = np.rint(sample["image"].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    common = np.logical_and.reduce(
        [np.isfinite(depth) & (depth >= 0.5) & (depth <= 80) for depth in depths.values()]
    )
    if not common.any():
        raise ValueError("No shared 3D comparison pixels")
    output.mkdir(parents=True)
    clouds = {}
    for name, depth in depths.items():
        run = output / name
        write_scene(
            run,
            sample,
            depth,
            record,
            {
                "source": name,
                "purpose": "review_preview",
                "metric_3d_accepted": False,
                "calibration_status": "needs_human_review",
                "manifest_sha256": digest,
                "geometry_report_sha256": sha256(geometry_report),
                "checkpoint_sha256": sha256({"m0": m0_path, "m1": m1_path}[name])
                if name != "target"
                else None,
            },
        )
        points = backproject(depth, record["K"], common)
        colors = image[common]
        write_ply(run / "cloud_supported.ply", points, colors)
        restored, restored_colors = read_ply(run / "cloud_supported.ply")
        if not np.array_equal(points, restored) or not np.array_equal(colors, restored_colors):
            raise ValueError("Supported PLY round trip failed")
        save_views(run / "views_supported.png", points, colors)
        clouds[name] = points
    save_comparison(output / "comparison.png", clouds, image[common])
    np.savez_compressed(output / "common_support.npz", mask=common)
    shutil.copy2(geometry_report, output / "geometry_report.json")
    write_json(
        output / "preview.json",
        {
            "purpose": "review_preview",
            "metric_3d_accepted": False,
            "calibration_status": "needs_human_review",
            "frame": record["id"],
            "split": record["split"],
            "manifest_sha256": digest,
            "geometry_report_sha256": sha256(geometry_report),
            "checkpoints": {"m0": sha256(m0_path), "m1": sha256(m1_path)},
            "common_support_pixels": int(np.count_nonzero(common)),
            "comparison_support": "same target-valid pixels with all depths in 0.5–80 m",
            "full_cloud_support": "dense 0.5–80 m prediction; outside target support unvalidated",
            "environment": environment(),
        },
    )
    print(f"Review scenes saved: {output}; metric 3D acceptance remains pending", flush=True)


def save_comparison(path, clouds, colors):
    from matplotlib import pyplot as plt

    stride = max(1, int(np.ceil(len(colors) / 30000)))
    colors = colors[::stride].astype(float) / 255
    all_points = np.concatenate(list(clouds.values()))
    lower, upper = np.min(all_points, axis=0), np.max(all_points, axis=0)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), height_ratios=[2, 1], layout="constrained")
    for column, name in enumerate(("target", "m1", "m0")):
        x, y, z = clouds[name][::stride].T
        axes[0, column].scatter(x, z, c=colors, s=0.5, rasterized=True)
        axes[0, column].set(
            xlim=(lower[0], upper[0]),
            ylim=(0, 80),
            xlabel="X right (m)",
            ylabel="Z forward (m)",
            title=name.upper(),
        )
        axes[1, column].scatter(z, y, c=colors, s=0.5, rasterized=True)
        axes[1, column].set(
            xlim=(0, 80),
            ylim=(upper[1], lower[1]),
            xlabel="Z forward (m)",
            ylabel="Y down (m)",
            title="Side view (independent axis scales)",
        )
        axes[0, column].set_aspect("equal", adjustable="box")
    fig.suptitle("Review preview: identical target-supported pixels; SC-K pending")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    write_json(
        Path(path).parent / "presentation.json",
        {
            "renderer_sha256": sha256(__file__),
            "image_sha256": sha256(path),
            "source_cloud_sha256": {
                name: sha256(Path(path).parent / name / "cloud_supported.ply") for name in clouds
            },
            "shared_coordinate_lower": lower.tolist(),
            "shared_coordinate_upper": upper.tolist(),
            "top_view_aspect": "equal",
            "side_view_aspect": "independent axis scales",
            "status": "review_preview_not_metric_3d_acceptance",
        },
    )
