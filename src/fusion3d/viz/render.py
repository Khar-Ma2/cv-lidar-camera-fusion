"""Headless figures with fixed depth scales and explicit camera axes."""

import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

from fusion3d.geometry.camera import backproject, camera_matrix
from fusion3d.viz.ply import read_ply, write_ply


def save_depth(path, depth, *, vmax=80, title="Depth (m)", mask=None):
    fig, axis = plt.subplots(figsize=(10, 3), layout="constrained")
    valid = np.isfinite(depth) & (depth > 0) if mask is None else np.asarray(mask, dtype=bool)
    picture = axis.imshow(np.ma.masked_where(~valid, depth), cmap="turbo", vmin=0, vmax=vmax)
    axis.set_title(title)
    axis.set_axis_off()
    fig.colorbar(picture, ax=axis, label="m")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_overlay(path, image, sparse):
    v, u = np.nonzero(np.isfinite(sparse) & (sparse > 0))
    fig, axis = plt.subplots(figsize=(10, 3), layout="constrained")
    axis.imshow(image)
    points = axis.scatter(u, v, c=sparse[v, u], cmap="turbo", vmin=0, vmax=80, s=2)
    axis.set_axis_off()
    fig.colorbar(points, ax=axis, label="Camera Z (m)")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_panel(path, image, sparse, prediction, target, *, prediction_title="Prediction (m)"):
    valid = np.isfinite(target) & (target > 0)
    error = np.ma.masked_where(~valid, np.abs(prediction - target))
    fig, grid = plt.subplots(5, 2, figsize=(12, 12), width_ratios=[1, 0.025], layout="constrained")
    axes = grid[:, 0]
    grid[0, 1].set_visible(False)
    axes[0].imshow(image)
    axes[0].set_title("RGB")
    for index, (axis, title, values, maximum) in enumerate(
        (
            (axes[1], "Sparse input (m)", np.ma.masked_where(sparse <= 0, sparse), 80),
            (axes[2], prediction_title, prediction, 80),
            (axes[3], "Target (m)", np.ma.masked_where(~valid, target), 80),
            (axes[4], "Absolute error on target pixels (m)", error, 20),
        ),
        start=1,
    ):
        picture = axis.imshow(values, cmap="turbo", vmin=0, vmax=maximum)
        axis.set_title(title)
        fig.colorbar(picture, cax=grid[index, 1], label="m")
    for axis in axes:
        axis.set_axis_off()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_views(path, points, colors, *, max_points=30000):
    if not len(points):
        raise ValueError("No points to render")
    stride = max(1, int(np.ceil(len(points) / max_points)))
    points, colors = points[::stride], colors[::stride].astype(float) / 255
    x, y, z = points.T
    fig = plt.figure(figsize=(14, 4), layout="constrained")
    bev = fig.add_subplot(131)
    bev.scatter(x, z, c=colors, s=0.5, rasterized=True)
    bev.set(xlabel="X right (m)", ylabel="Z forward (m)", title="Bird's-eye view")
    bev.set_aspect("equal", adjustable="datalim")
    side = fig.add_subplot(132)
    side.scatter(z, y, c=colors, s=0.5, rasterized=True)
    side.set(xlabel="Z forward (m)", ylabel="Y down (m)", title="Side view")
    side.invert_yaxis()
    side.set_aspect("equal", adjustable="datalim")
    perspective = fig.add_subplot(133, projection="3d")
    perspective.scatter(x, z, -y, c=colors, s=0.5, rasterized=True)
    perspective.set(
        xlabel="X right (m)", ylabel="Z forward (m)", zlabel="-Y up (m)", title="Camera-frame cloud"
    )
    perspective.view_init(elev=15, azim=-80)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def export_scene(
    output, image, sparse, depth, target, K, *, exports=None, max_points=30000, timings=None
):
    output = Path(output)
    camera_matrix(K)
    if (
        image.shape != (*depth.shape, 3)
        or sparse.shape != depth.shape
        or target.shape != depth.shape
    ):
        raise ValueError("Scene arrays must have matching pixel dimensions")
    if not np.isfinite(depth).all():
        raise ValueError("Prediction contains non-finite values")
    selected = {"depth", "images", "cloud", "views"} if exports is None else set(exports)
    if not selected or not selected <= {"depth", "images", "cloud", "views"}:
        raise ValueError("Unknown export selection")
    if max_points < 1:
        raise ValueError("max_points must be positive")
    mask = (depth >= 0.5) & (depth <= 80)
    if not mask.any():
        raise ValueError("No predicted points in the 0.5–80 m export range")
    output.mkdir(parents=True, exist_ok=True)
    timing = timings if timings is not None else {}
    if "depth" in selected:
        started = time.perf_counter()
        np.save(output / "depth_pred.npy", np.asarray(depth, dtype=np.float32), allow_pickle=False)
        timing["depth"] = time.perf_counter() - started
    if selected & {"cloud", "views"}:
        started = time.perf_counter()
        points = backproject(depth, K, mask)
        colors = np.asarray(image, dtype=np.uint8)[mask]
        timing["backprojection"] = time.perf_counter() - started
    if "cloud" in selected:
        started = time.perf_counter()
        write_ply(output / "cloud.ply", points, colors)
        restored, restored_colors = read_ply(output / "cloud.ply")
        if not np.array_equal(points, restored) or not np.array_equal(colors, restored_colors):
            raise ValueError("PLY round trip failed")
        timing["cloud_write_and_verify"] = time.perf_counter() - started
    if "images" in selected:
        started = time.perf_counter()
        save_depth(output / "depth_pred.png", depth)
        save_depth(output / "depth_gt.png", target)
        error = np.where(target > 0, np.abs(depth - target), 0)
        save_depth(
            output / "error.png",
            error,
            vmax=20,
            title="Absolute error on target pixels (m)",
            mask=target > 0,
        )
        save_overlay(output / "overlay.png", image, sparse)
        save_panel(output / "panel.png", image, sparse, depth, target)
        timing["images"] = time.perf_counter() - started
    if "views" in selected:
        started = time.perf_counter()
        save_views(output / "views.png", points, colors, max_points=max_points)
        timing["views"] = time.perf_counter() - started
    return int(mask.sum())


def view_scene(run, interactive=False):
    run = Path(run)
    points, colors = read_ply(run / "cloud.ply")
    save_views(run / "views.png", points, colors)
    if interactive:
        try:
            import open3d as o3d
        except ImportError as error:
            raise ValueError(
                "Interactive viewing requires the viewer extra: uv sync --extra viewer"
            ) from error
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(points.astype(float))
        cloud.colors = o3d.utility.Vector3dVector(colors.astype(float) / 255)
        o3d.visualization.draw_geometries([cloud])


def save_training_plot(csv_path, output):
    import csv

    with Path(csv_path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Training log contains no epochs")
    epochs = [int(row["epoch"]) + 1 for row in rows]
    losses = [float(row["loss"]) if row["loss"] else np.nan for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].plot(epochs, losses, marker="o")
    axes[0].set(xlabel="Completed epoch", ylabel="Masked training L1 (normalized depth)")
    axes[1].plot(epochs, [float(row["dev_mae_m"]) for row in rows], marker="o")
    axes[1].set(xlabel="Completed epoch", ylabel="Dev held-out MAE (m)")
    for axis in axes:
        axis.grid(alpha=0.3)
    fig.savefig(output, dpi=120)
    plt.close(fig)
