"""Test scan-time compensation using KITTI OXTS poses and acquisition timestamps."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

from fusion3d.data.prepare import sha256, write_json
from fusion3d.geometry.kitti import (
    lidar_to_depth,
    load_calibration,
    read_calibration,
    read_velodyne,
)


def times(path):
    return np.array(Path(path).read_text().splitlines(), dtype="datetime64[ns]")


def score(projected, expected, **labels):
    overlap = (projected > 0) & (expected > 0)
    difference = projected[overlap].astype(np.float64) - expected[overlap]
    return labels | {
        "overlap": int(np.count_nonzero(overlap)),
        "overlap_fraction_of_reference": float(
            np.divide(np.count_nonzero(overlap), np.count_nonzero(expected > 0))
        ),
        "median_signed_difference_m": float(np.median(difference)),
        "median_absolute_difference_m": float(np.median(np.abs(difference))),
        "within_one_png_step": int(np.count_nonzero(np.abs(difference) <= 1 / 256)),
    }


def motion_variants(root, reference, output):
    root = Path(root)
    drive = root / "2011_09_26/2011_09_26_drive_0002_sync"
    scan = drive / "velodyne_points/data/0000000005.bin"
    raw = read_velodyne(scan)
    timestamps = times(drive / "oxts/timestamps.txt")
    origin = timestamps[4]

    def seconds(value):
        return (value - origin).astype("timedelta64[ns]").astype(np.float64) / 1e9

    pose_times = seconds(timestamps[[4, 5, 6]])
    packets = np.stack([np.loadtxt(drive / f"oxts/data/{i:010d}.txt") for i in (4, 5, 6)])
    scale = np.cos(np.deg2rad(packets[0, 0]))
    translations = np.column_stack(
        [
            6378137 * scale * np.deg2rad(packets[:, 1]),
            6378137 * scale * np.log(np.tan(np.pi / 4 + np.deg2rad(packets[:, 0]) / 2)),
            packets[:, 2],
        ]
    )
    translations -= translations[0]
    rotations = Rotation.from_euler("ZYX", packets[:, [5, 4, 3]])
    imu_path = root / "2011_09_26/calib_imu_to_velo.txt"
    imu = read_calibration(imu_path)
    R = imu["R"].reshape(3, 3)
    T = imu["T"]
    points_imu = (raw[:, :3].astype(np.float64) - T) @ R
    trigger = seconds(times(drive / "velodyne_points/timestamps.txt")[5])
    camera_time = seconds(times(drive / "image_02/timestamps.txt")[5])
    start = seconds(times(drive / "velodyne_points/timestamps_start.txt")[5])
    end = seconds(times(drive / "velodyne_points/timestamps_end.txt")[5])
    angle = np.arctan2(raw[:, 1].astype(np.float64), raw[:, 0].astype(np.float64))
    calibration = load_calibration(
        root / "2011_09_26/calib_cam_to_cam.txt",
        root / "2011_09_26/calib_velo_to_cam.txt",
        "02",
        (13, 23),
    )
    with Image.open(reference) as picture:
        expected = np.asarray(picture).astype(np.float64) / 256
    rows = []
    pose_time_bases = {
        "oxts_timestamps": pose_times,
        "lidar_index_timestamps": seconds(
            times(drive / "velodyne_points/timestamps.txt")[[4, 5, 6]]
        ),
        "image_index_timestamps": seconds(times(drive / "image_02/timestamps.txt")[[4, 5, 6]]),
    }
    for pose_basis, direction in [(name, sign) for name in pose_time_bases for sign in (1, -1)]:
        pose_times = pose_time_bases[pose_basis]
        interpolator = Slerp(pose_times, rotations)
        acquisition = trigger + direction * angle / (2 * np.pi) * (end - start)
        point_rotations = interpolator(acquisition)
        point_translations = np.column_stack(
            [np.interp(acquisition, pose_times, translations[:, i]) for i in range(3)]
        )
        world = point_rotations.apply(points_imu) + point_translations
        for name, target in (("lidar_trigger", trigger), ("camera_timestamp", camera_time)):
            target_translation = np.array(
                [np.interp(target, pose_times, translations[:, i]) for i in range(3)]
            )
            corrected_imu = interpolator([target]).inv().apply(world - target_translation)
            corrected_velo = corrected_imu @ R.T + T
            projected = lidar_to_depth(corrected_velo, calibration, expected.shape)
            rows.append(
                score(
                    projected,
                    expected,
                    pose_time_basis=pose_basis,
                    angular_direction=direction,
                    reference_time=name,
                )
            )
    for previous, following in ((0, 1), (1, 2), (0, 2)):
        delta_rotation = rotations[previous].inv() * rotations[following]
        delta_translation = (
            rotations[1].inv().apply(translations[following] - translations[previous])
        )
        lidar_times = pose_time_bases["lidar_index_timestamps"]
        fraction = (
            -angle / (2 * np.pi) * (end - start) / (lidar_times[following] - lidar_times[previous])
        )
        correction = Rotation.from_rotvec(fraction[:, None] * delta_rotation.as_rotvec())
        corrected_imu = correction.apply(points_imu) + fraction[:, None] * delta_translation
        corrected_velo = corrected_imu @ R.T + T
        projected = lidar_to_depth(corrected_velo, calibration, expected.shape)
        rows.append(
            score(
                projected,
                expected,
                pose_time_basis=f"constant_pose_{previous + 4}_{following + 4}",
                angular_direction=-1,
                reference_time="lidar_trigger",
            )
        )
    rows.append(
        score(
            lidar_to_depth(raw, calibration, expected.shape),
            expected,
            pose_time_basis="static",
            angular_direction=0,
            reference_time="none",
        )
    )
    sources = [
        scan,
        Path(reference),
        imu_path,
        root / "2011_09_26/calib_cam_to_cam.txt",
        root / "2011_09_26/calib_velo_to_cam.txt",
        *[drive / f"oxts/data/{i:010d}.txt" for i in (4, 5, 6)],
        *[
            drive / name
            for name in (
                "oxts/timestamps.txt",
                "image_02/timestamps.txt",
                "velodyne_points/timestamps.txt",
                "velodyne_points/timestamps_start.txt",
                "velodyne_points/timestamps_end.txt",
            )
        ],
    ]
    result = {
        "assumptions": [
            "Constant scan angular velocity",
            "Linear OXTS translation interpolation",
            "SLERP OXTS orientation interpolation",
        ],
        "reference_sha256": sha256(reference),
        "scan_sha256": sha256(scan),
        "camera_minus_lidar_trigger_seconds": float(camera_time - trigger),
        "scan_period_seconds": float(end - start),
        "variants": rows,
        "sources_sha256": {str(path): sha256(path) for path in sources},
        "status": "diagnostic_hypotheses_not_official_preprocessing",
        "script_sha256": sha256(__file__),
        "frame_index": 5,
        "camera": "02",
        "crop": [13, 23],
        "oxts_indices": [4, 5, 6],
        "references": ["https://www.cvlibs.net/publications/Geiger2013IJRR.pdf"],
    }
    write_json(output, result)
    for row in rows:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/kitti-raw-check")
    parser.add_argument("--reference", default="outputs/kitti-geometry/official_sparse.png")
    parser.add_argument("--output", default="outputs/kitti-geometry/motion-diagnostics.json")
    args = parser.parse_args()
    motion_variants(args.root, args.reference, args.output)
