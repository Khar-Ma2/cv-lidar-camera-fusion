"""Калібрування KITTI з урахуванням зсуву вибраної камери."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fusion3d.utils.camera import camera_matrix, project, rasterize, transformed_intrinsics


def read_calibration(path):
    """Прочитати числові поля текстового калібрування KITTI; пропустити часові мітки."""
    values = {}
    for line in Path(path).read_text().splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        try:
            values[key] = np.asarray([float(item) for item in value.split()], dtype=np.float64)
        except ValueError:
            continue  # KITTI також містить нечислову часову мітку калібрування.
    return values


@dataclass(frozen=True)
class Calibration:
    """Внутрішня матриця K і однорідне перетворення Velodyne → вибрана камера."""

    K: np.ndarray
    velo_to_camera: np.ndarray

    def transform(self, points):
        """Перевести XYZ із [N,3] або XYZ+reflectance із [N,4] у координати камери [N,3]."""
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] not in {3, 4}:
            raise ValueError("Velodyne points must have shape [N,3] or [N,4]")
        homogeneous = np.column_stack([points[:, :3], np.ones(len(points))])
        return (homogeneous @ self.velo_to_camera.T)[:, :3]


def load_calibration(camera_path, velo_path, camera="02", crop=(0, 0)):
    """Зібрати калібрування вибраної камери з двох файлів KITTI.

    camera_path містить P_rect і ректифікацію, velo_path – R,T LiDAR.
    Ураховує зсув вибраної камери та crop=(left,top); перевіряє матриці
    повороту. Повертає Calibration з K і перетворенням Velodyne → camera.
    """
    if camera not in {"00", "01", "02", "03"}:
        raise ValueError("KITTI camera must be 00, 01, 02 or 03")
    cameras, velo = read_calibration(camera_path), read_calibration(velo_path)
    try:
        projection = cameras[f"P_rect_{camera}"].reshape(3, 4)
        rectification = cameras["R_rect_00"].reshape(3, 3)
        rotation, translation = velo["R"].reshape(3, 3), velo["T"].reshape(3)
    except (KeyError, ValueError) as error:
        raise ValueError("Incomplete KITTI calibration") from error
    matrix = camera_matrix(projection[:, :3])
    if not all(
        np.isfinite(item).all() for item in (projection, rectification, rotation, translation)
    ):
        raise ValueError("Calibration contains non-finite values")
    for value in (rotation, rectification):
        if not np.allclose(value.T @ value, np.eye(3), atol=1e-5) or not np.isclose(
            np.linalg.det(value), 1, atol=1e-5
        ):
            raise ValueError("Calibration rotation is not a proper rotation")
    velo_to_reference = np.eye(4)
    velo_to_reference[:3, :3], velo_to_reference[:3, 3] = rotation, translation
    rectify = np.eye(4)
    rectify[:3, :3] = rectification
    reference_to_camera = np.eye(4)
    reference_to_camera[:3, 3] = np.linalg.solve(matrix, projection[:, 3])
    # Четвертий стовпець P_rect задає зсув вибраної камери від опорної.
    # Включаємо його в 3D-перетворення, щоб проєкція й відновлення XYZ мали спільний початок.
    return Calibration(
        transformed_intrinsics(matrix, crop=crop), reference_to_camera @ rectify @ velo_to_reference
    )


def read_velodyne(path):
    """Прочитати бінарні float32-записи KITTI як масив [N,4]: XYZ у метрах і reflectance."""
    data = np.fromfile(path, dtype="<f4")
    if data.size % 4:
        raise ValueError("Velodyne .bin must contain float32 x,y,z,reflectance records")
    return data.reshape(-1, 4)


def lidar_to_depth(points_velo, calib, image_shape):
    """Перевести points_velo в камеру та растеризувати найближчі Z у карту image_shape=(H,W)."""
    uv, z = project(calib.transform(points_velo), calib.K)
    return rasterize(uv, z, image_shape)
