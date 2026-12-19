"""Оцінювання інтерполяції та RGB+LiDAR CNN на повній частині набору."""

import argparse

from fusion3d.evaluation.benchmark import compare


def main():
    """Прочитати CLI оцінювання та порівняти готову CNN з інтерполяцією на dev/test."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--m0", default="outputs/submission/weights/m0-best.pt", help="M0 checkpoint"
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    compare(args.m0, args.split, args.output, args.manifest)


if __name__ == "__main__":
    main()
