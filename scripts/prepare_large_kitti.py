"""Prepare the enlarged official KITTI training subset outside the training engine."""

from fusion3d.data.kitti_large import prepare_large

if __name__ == "__main__":
    prepare_large("configs/kitti-large-source.toml")
