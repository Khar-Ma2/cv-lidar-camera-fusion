"""Prepare and publish three fit-frame previews for a separate calibration review."""

import argparse
import copy
import tomllib
from pathlib import Path

from check_kitti_raw import run_check

from fusion3d.geometry.checks import validate_geometry_report
from fusion3d.scene_comparison import preview_scenes
from fusion3d.storage import load_store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/scene-review.toml")
    args = parser.parse_args()
    with Path(args.config).open("rb") as stream:
        config = tomllib.load(stream)
    with Path(config["geometry_source"]).open("rb") as stream:
        source = tomllib.load(stream)
    store = load_store(config["storage"])
    prefix = source["frame_id"].rsplit("_", 1)[0]
    for frame in config["frames"]:
        if frame.rsplit("_", 1)[0] != prefix:
            raise ValueError("This raw source configuration covers one drive and camera")
        number = int(frame.rsplit("_", 1)[1])
        output = Path(f"{config['output_prefix']}-{number:04d}")
        geometry = Path(f"outputs/kitti-geometry-{number:04d}")
        if frame == source["frame_id"]:
            geometry = Path(source["output"])
        report = geometry / "reprojection.json"
        if report.exists():
            record, _ = validate_geometry_report(config["manifest"], report)
            if record["id"] != frame:
                raise ValueError("Existing geometry report refers to a different frame")
        else:
            frame_source = copy.deepcopy(source)
            frame_source.update(frame_id=frame, output=str(geometry), manifest=config["manifest"])
            for archive in frame_source["archives"]:
                for role in ("image", "velodyne"):
                    if role in archive["members"]:
                        path = Path(archive["members"][role])
                        archive["members"][role] = str(
                            path.with_name(f"{number:010d}{path.suffix}")
                        )
            report = run_check(frame_source)
        print("Preparing review frame:", frame, flush=True)
        preview_scenes(
            Path(config["checkpoint_root"]) / "m0/best.pt",
            Path(config["checkpoint_root"]) / "m1/best.pt",
            config["manifest"],
            report,
            output,
        )
        if (geometry / "comparison.json").exists():
            store.publish_geometry(geometry)
        store.publish_scenes(output)


if __name__ == "__main__":
    main()
