"""Prepare the enlarged official KITTI training subset outside the training engine."""

from pathlib import Path

from fusion3d.data.kitti_large import prepare_large
from fusion3d.data.restore import reconcile_manifest

if __name__ == "__main__":
    reconcile_manifest(
        Path("data/prepared-kitti/manifest.json"),
        Path("checkpoints/kitti-sparse-residual/m1/manifest.json"),
    )
    prepare_large("configs/kitti-large-source.toml")
