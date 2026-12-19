"""Рисунки глибин і хмар точок із фіксованими шкалами та явними осями камери."""

import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

from fusion3d.utils.camera import backproject, camera_matrix
from fusion3d.utils.ply import read_ply, write_ply


def save_depth(path, depth, *, vmax=80, title="Depth (m)", mask=None):
    """Зберегти карту depth [H,W] у метрах із колірною шкалою 0–vmax; mask приховує невідомі
    пікселі.
    """
    fig, axis = plt.subplots(figsize=(10, 3), layout="constrained")
    valid = np.isfinite(depth) & (depth > 0) if mask is None else np.asarray(mask, dtype=bool)
    picture = axis.imshow(np.ma.masked_where(~valid, depth), cmap="turbo", vmin=0, vmax=vmax)
    axis.set_title(title)
    axis.set_axis_off()
    fig.colorbar(picture, ax=axis, label="m")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_overlay(path, image, sparse):
    """Зберегти RGB image з точками sparse, забарвленими за виміряною глибиною в метрах."""
    v, u = np.nonzero(np.isfinite(sparse) & (sparse > 0))
    fig, axis = plt.subplots(figsize=(10, 3), layout="constrained")
    axis.imshow(image)
    points = axis.scatter(u, v, c=sparse[v, u], cmap="turbo", vmin=0, vmax=80, s=2)
    axis.set_axis_off()
    fig.colorbar(points, ax=axis, label="Camera Z (m)")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_panel(path, image, sparse, prediction, target, *, prediction_title="Prediction (m)"):
    """Зберегти порівняння RGB, sparse, prediction, target та похибки на відомому еталоні; глибини
    – у метрах.
    """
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


def cloud_image(points, colors, K, image_shape, *, far=80, camera_offset=(0.8, -0.2, 0)):
    """Спроєктувати справжні кольорові 3D-точки зі зміщеної віртуальної камери.

    points і colors мають форму [N,3], K – [3,3], image_shape – (H,W).
    camera_offset та far задані в метрах. Повертає RGB uint8 [H,W,3]
    із найближчою видимою точкою в кожному пікселі. Порожні пікселі білі;
    поверхні й RGB-тло не домальовуються.
    """
    height, width = image_shape
    canvas = np.full((height * width, 3), 255, dtype=np.uint8)
    points = np.asarray(points, dtype=np.float64)
    colors = np.asarray(colors, dtype=np.uint8)
    valid = np.isfinite(points).all(axis=1) & (points[:, 2] >= 0.5) & (points[:, 2] <= far)
    shifted = points[valid] - np.asarray(camera_offset)
    colors = colors[valid]
    visible = shifted[:, 2] > 0
    shifted, colors = shifted[visible], colors[visible]
    projected = shifted @ camera_matrix(K).T
    pixels = np.rint(projected[:, :2] / projected[:, 2:3]).astype(np.int64)
    inside = ((pixels >= 0) & (pixels < (width, height))).all(axis=1)
    pixels, colors, distance = pixels[inside], colors[inside], shifted[inside, 2]
    indices = pixels[:, 1] * width + pixels[:, 0]
    # Перша точка пікселя після сортування за глибиною є видимою.
    order = np.argsort(distance, kind="stable")
    indices, colors = indices[order], colors[order]
    unique, first = np.unique(indices, return_index=True)
    canvas[unique] = colors[first]
    return canvas.reshape(height, width, 3)


def save_cloud_comparison(path, image, sparse_points, sparse_colors, points, colors, K, *, far=80):
    """Зберегти RGB та проєкції LiDAR/CNN з однакової віртуальної камери й межею far у метрах."""
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), layout="constrained")
    axes[0].imshow(image)
    axes[0].set_title("Original RGB (camera position)")
    for axis, cloud, rgb, title in (
        (axes[1], sparse_points, sparse_colors, "Measured LiDAR"),
        (axes[2], points, colors, "CNN prediction"),
    ):
        axis.imshow(cloud_image(cloud, rgb, K, image.shape[:2], far=far))
        axis.set_title(f"{title}: virtual camera 0.8 m right, 0.2 m up; Z <= {far} m")
    for axis in axes:
        axis.set_axis_off()
    fig.suptitle("Colored 3D points; white = no visible point; no surface interpolation")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_views(path, points, colors, *, max_points=100000):
    """Зберегти вигляд згори та 3D-вигляд XYZ/RGB; max_points обмежує лише рисунок, не вихідний
    PLY.
    """
    if not len(points):
        raise ValueError("No points to render")
    # Відтворювана випадкова вибірка усуває смуги від порядку обходу пікселів.
    if len(points) > max_points:
        selected = np.random.default_rng(0).choice(len(points), max_points, replace=False)
        points, colors = points[selected], colors[selected]
    colors = colors.astype(float) / 255
    x, y, z = points.T
    fig = plt.figure(figsize=(14, 6), layout="constrained")
    bev = fig.add_subplot(121)
    bev.scatter(x, z, c=colors, s=1, rasterized=True)
    bev.set(xlabel="X right (m)", ylabel="Z forward (m)", title="Full cloud: bird's-eye view")
    bev.set_aspect("equal", adjustable="datalim")
    perspective = fig.add_subplot(122, projection="3d")
    perspective.scatter(x, z, -y, c=colors, s=1, depthshade=False, rasterized=True)
    low = np.min(points * (1, 1, -1), axis=0)
    high = np.max(points * (1, 1, -1), axis=0)
    perspective.set_box_aspect(np.maximum((high - low)[[0, 2, 1]], 0.01))
    perspective.set(
        xlabel="X right (m)",
        ylabel="Z forward (m)",
        zlabel="-Y up (m)",
        title="Full cloud: equal metric scale",
    )
    perspective.view_init(elev=8, azim=-95)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def export_scene(
    output, image, sparse, depth, target, K, *, exports=None, max_points=100000, timings=None
):
    """Експортувати прогноз сцени у вибраних форматах і повернути число точок.

    image – RGB uint8 [H,W,3]; sparse, depth і target – [H,W] у метрах;
    K – калібрування камери. exports вибирає depth (NPY), images (PNG),
    cloud (PLY) і views (проєкції). Хмара містить точки 0.5–80 м;
    max_points обмежує лише 3D-рисунок. timings за наявності заповнюється
    тривалістю етапів. Файли записуються в output.
    """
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
        sparse_mask = np.isfinite(sparse) & (sparse >= 0.5) & (sparse <= 80)
        sparse_points = backproject(sparse, K, sparse_mask)
        sparse_colors = np.asarray(image, dtype=np.uint8)[sparse_mask]
        for name, far in (("cloud-comparison.png", 80), ("cloud-near.png", 30)):
            save_cloud_comparison(
                output / name, image, sparse_points, sparse_colors, points, colors, K, far=far
            )
        timing["views"] = time.perf_counter() - started
    return int(mask.sum())


def save_training_plot(csv_path, output):
    """Побудувати за CSV журналом криві навчального L1 і dev MAE та зберегти рисунок у output."""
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
