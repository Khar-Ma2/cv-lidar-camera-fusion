"""Підготовка KITTI за окремою конфігурацією джерел."""

import argparse

from fusion3d.data.kitti_large import prepare_large
from fusion3d.data.kitti_selection import prepare_from_config


def main():
    """Прочитати --selection і --config та запустити відповідний спосіб підготовки KITTI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selection", action="store_true", help="Prepare the reference selection first"
    )
    parser.add_argument("--config", help="Source configuration; defaults depend on --selection")
    args = parser.parse_args()
    config = args.config or (
        "configs/kitti-selection-source.toml"
        if args.selection
        else "configs/kitti-large-source.toml"
    )
    (prepare_from_config if args.selection else prepare_large)(config)


if __name__ == "__main__":
    main()
