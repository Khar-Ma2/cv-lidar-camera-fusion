"""Геометрія камери: X праворуч, Y вниз, Z уперед."""

import numpy as np


def camera_matrix(value):
    """Перевірити K як скінченну верхньотрикутну матрицю [3,3] і повернути float64-масив."""
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("K must be a finite 3x3 matrix")
    if not np.allclose(matrix[2], [0, 0, 1]) or matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
        raise ValueError("K must have positive focal lengths and last row [0,0,1]")
    if not np.isclose(matrix[1, 0], 0):
        raise ValueError("K must be upper triangular")
    return matrix


def project(points_cam, K):
    """Спроєктувати points_cam [N,3] у координатах камери через K.

    Повертає (uv [N,2], z [N]); uv задані в пікселях, z – у метрах,
    як і вхідні координати. Для нечислових точок або Z≤0 uv містить NaN.
    """
    points = np.asarray(points_cam, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Camera points must have shape [N,3]")
    matrix = camera_matrix(K)
    z = points[:, 2].copy()
    valid = np.isfinite(points).all(axis=1) & (z > 0)
    uv = np.full((len(points), 2), np.nan)
    homogeneous = points[valid] @ matrix.T
    uv[valid] = homogeneous[:, :2] / homogeneous[:, 2:3]
    return uv, z


def backproject(depth, K, mask=None):
    """Відновити XYZ камери з карти глибини depth [H,W] у метрах.

    K задає внутрішнє калібрування; mask за наявності додатково обмежує
    вибір. Повертає float32 [N,3] для додатних скінченних глибин у порядку
    обходу пікселів по рядках. Осі: X праворуч, Y вниз, Z уперед.
    """
    depth = np.asarray(depth, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError("Depth must have shape [H,W]")
    valid = np.isfinite(depth) & (depth > 0)
    if mask is not None:
        if np.shape(mask) != depth.shape:
            raise ValueError("Depth and mask shapes differ")
        valid &= np.asarray(mask, dtype=bool)
    v, u = np.nonzero(valid)
    rays = np.column_stack([u, v, np.ones(len(u))]) @ np.linalg.inv(camera_matrix(K)).T
    return (rays * depth[valid, None]).astype(np.float32)


def rasterize(uv, z, image_shape):
    """Побудувати карту Z [H,W] із піксельних uv [N,2] і глибин z [N].

    Округлює піксель як floor(uv+0.5). Якщо точок кілька, зберігає
    найближчу додатну глибину; порожні пікселі залишаються нульовими.
    """
    uv, z = np.asarray(uv), np.asarray(z)
    height, width = image_shape
    if height < 1 or width < 1 or uv.shape != (len(z), 2):
        raise ValueError("Invalid projection arrays or image shape")
    valid = np.isfinite(uv).all(axis=1) & np.isfinite(z) & (z > 0)
    valid &= (uv[:, 0] >= -0.5) & (uv[:, 0] < width - 0.5)
    valid &= (uv[:, 1] >= -0.5) & (uv[:, 1] < height - 0.5)
    pixels = np.floor(uv[valid] + 0.5).astype(np.int64)
    output = np.full(height * width, np.inf, dtype=np.float64)
    np.minimum.at(output, pixels[:, 1] * width + pixels[:, 0], z[valid])
    output[~np.isfinite(output)] = 0
    return output.reshape(height, width).astype(np.float32)


def transformed_intrinsics(K, *, crop=(0, 0), scale=(1.0, 1.0)):
    """Скоригувати K після масштабування scale=(sx,sy) і crop=(left,top) з half-pixel центрами."""
    left, top = crop
    sx, sy = scale
    if min(sx, sy) <= 0 or not np.isfinite([left, top, sx, sy]).all():
        raise ValueError("Invalid crop or resize scale")
    transform = np.array([[sx, 0, (sx - 1) / 2 - left], [0, sy, (sy - 1) / 2 - top], [0, 0, 1]])
    return camera_matrix(transform @ camera_matrix(K))
