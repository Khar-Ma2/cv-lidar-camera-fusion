"""KITTI raw calibration, including the rectified colour-camera translation."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fusion3d.geometry.camera import camera_matrix, project, rasterize, transformed_intrinsics


def read_calibration(path):
    values = {}
    for line in Path(path).read_text().splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        try:
            values[key] = np.asarray([float(item) for item in value.split()], dtype=np.float64)
        except ValueError:
            continue  # KITTI also includes a human-readable calibration timestamp.
    return values


@dataclass(frozen=True)
class Calibration:
    K: np.ndarray
    velo_to_camera: np.ndarray

    def transform(self, points):
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] not in {3, 4}:
            raise ValueError("Velodyne points must have shape [N,3] or [N,4]")
        homogeneous = np.column_stack([points[:, :3], np.ones(len(points))])
        return (homogeneous @ self.velo_to_camera.T)[:, :3]


def load_calibration(camera_path, velo_path, camera="02", crop=(0, 0)):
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
    # P_rect maps the rectified reference camera to the selected camera. Absorb its fourth
    # column into the 3D transform so both projection and backprojection use the same origin.
    return Calibration(
        transformed_intrinsics(matrix, crop=crop), reference_to_camera @ rectify @ velo_to_reference
    )


def read_velodyne(path):
    data = np.fromfile(path, dtype="<f4")
    if data.size % 4:
        raise ValueError("Velodyne .bin must contain float32 x,y,z,reflectance records")
    return data.reshape(-1, 4)


def lidar_to_depth(points_velo, calib, image_shape):
    uv, z = project(calib.transform(points_velo), calib.K)
    return rasterize(uv, z, image_shape)
