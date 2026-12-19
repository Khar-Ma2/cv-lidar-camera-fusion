"""Навчання RGB+LiDAR CNN на віддаленій машині з CUDA."""

import argparse
from pathlib import Path

from fusion3d.training.config import load_config
from fusion3d.training.engine import train
from fusion3d.training.storage import load_store


def main():
    """Прочитати конфігурацію й сховище з CLI та відновити last.pt або почати нове GPU-навчання."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/kitti-large-finetune.toml")
    parser.add_argument("--storage", help="Optional Hugging Face storage configuration")
    args = parser.parse_args()
    config = load_config(args.config)
    storage = load_store(args.storage) if args.storage else None
    last = Path(config.output) / "m0" / "last.pt"
    train(config, resume=last if last.exists() else None, checkpoint_store=storage)


if __name__ == "__main__":
    main()
