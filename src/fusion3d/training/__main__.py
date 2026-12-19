"""Train M0/M1 on a remote CUDA machine."""

import argparse
from pathlib import Path

from fusion3d.training.config import load_config
from fusion3d.training.engine import train
from fusion3d.training.storage import load_store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/kitti-large-finetune.toml")
    parser.add_argument("--model", choices=("m0", "m1", "both"), default="both")
    parser.add_argument("--storage", help="Optional Hugging Face storage configuration")
    args = parser.parse_args()
    config = load_config(args.config)
    storage = load_store(args.storage) if args.storage else None
    for variant in ("m0", "m1") if args.model == "both" else (args.model,):
        last = Path(config.output) / variant / "last.pt"
        train(config, variant, resume=last if last.exists() else None, checkpoint_store=storage)


if __name__ == "__main__":
    main()
