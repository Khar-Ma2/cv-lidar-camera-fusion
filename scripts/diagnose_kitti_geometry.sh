#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
reference="${1:-data/kitti-selection-cache/selection/depth_selection/val_selection_cropped/velodyne_raw/2011_09_26_drive_0002_sync_velodyne_raw_0000000005_image_02.png}"
python scripts/check_kitti_raw.py --config configs/kitti-raw-check.toml
python scripts/diagnose_kitti_projection.py \
    --camera data/kitti-raw-check/2011_09_26/calib_cam_to_cam.txt \
    --transform data/kitti-raw-check/2011_09_26/calib_velo_to_cam.txt \
    --scan data/kitti-raw-check/2011_09_26/2011_09_26_drive_0002_sync/velodyne_points/data/0000000005.bin \
    --reference "$reference" --crop 13 23 \
    --output outputs/kitti-geometry/projection-conventions.json
python scripts/diagnose_kitti_motion.py --reference "$reference"
python -m fusion3d.cli publish-geometry --run outputs/kitti-geometry
