"""Підготовка KITTI selection із розділенням поїздок між частинами набору."""

import io
import re
import tomllib
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from fusion3d.data.prepare import import_real
from fusion3d.data.sources import ArchiveSource, HttpArchive, LocalArchive, dataset_url
from fusion3d.utils.files import sha256, write_json


def prepare_selection(source: ArchiveSource, cache, destination, splits):
    """Підготувати офіційну cropped selection із заданим розбиттям по поїздках.

    source реалізує ArchiveSource, cache зберігає архів і розпаковані файли,
    destination – NPZ та manifest. splits відображає fit/dev/test у списки
    неперетинних поїздок. Зіставляє RGB, LiDAR, еталон та K за іменами,
    перевіряє розміри й повертає manifest через import_real.
    """
    cache, destination = Path(cache), Path(destination)
    if (destination / "manifest.json").exists():
        raise ValueError("Destination already has a manifest")
    if set(splits) != {"fit", "dev", "test"} or not all(splits.values()):
        raise ValueError("Specify nonempty fit/dev/test drive lists")
    assignments = {}
    for split, drives in splits.items():
        for drive in drives:
            if not re.fullmatch(r"\d{4}_\d{2}_\d{2}_drive_\d{4}_sync", drive):
                raise ValueError(f"Invalid drive: {drive}")
            if drive in assignments:
                raise ValueError(f"Drive appears in multiple splits: {drive}")
            assignments[drive] = split
    archive_path = source.materialize(cache)
    records, counts = [], dict.fromkeys(assignments, 0)
    extracted = cache / "selection"
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Duplicate ZIP member names")
        pattern = re.compile(
            r"depth_selection/val_selection_cropped/image/"
            r"(?P<drive>\d{4}_\d{2}_\d{2}_drive_\d{4}_sync)_image_"
            r"(?P<frame>\d+)_image_(?P<camera>0[23])\.png"
        )
        for name in sorted(names):
            match = pattern.fullmatch(name)
            if not match or match["drive"] not in assignments:
                continue
            drive, camera = match["drive"], match["camera"]
            prefix = "depth_selection/val_selection_cropped"
            paths = {"image": name}
            for key, folder in (("sparse", "velodyne_raw"), ("target", "groundtruth_depth")):
                filename = Path(name).name.replace("_image_", f"_{folder}_", 1)
                paths[key] = f"{prefix}/{folder}/{filename}"
            intrinsic_path = f"{prefix}/intrinsics/{Path(name).stem}.txt"
            intrinsic_bytes = archive.read(intrinsic_path)
            matrix = np.loadtxt(io.BytesIO(intrinsic_bytes)).reshape(3, 3)
            if (
                not np.isfinite(matrix).all()
                or matrix[0, 0] <= 0
                or matrix[1, 1] <= 0
                or not np.allclose(matrix[2], [0, 0, 1])
            ):
                raise ValueError(f"Invalid camera matrix: {intrinsic_path}")
            for key, member in paths.items():
                target = extracted / member
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(member))
                paths[key] = str(target.resolve())
            # Перевіряємо розмір RGB до запису індексу; import_real звіряє карти глибини.
            with Image.open(paths["image"]) as image:
                if image.size != (1216, 352):
                    raise ValueError("Unexpected KITTI selection image size")
            intrinsic_file = extracted / intrinsic_path
            intrinsic_file.parent.mkdir(parents=True, exist_ok=True)
            intrinsic_file.write_bytes(intrinsic_bytes)
            records.append(
                {
                    "id": f"{drive}_image_{camera}_{match['frame']}",
                    "drive": drive,
                    "camera": camera,
                    "split": assignments[drive],
                    "K": matrix.tolist(),
                    "intrinsics_sha256": sha256(intrinsic_file),
                    **paths,
                }
            )
            counts[drive] += 1
    if not records or any(count == 0 for count in counts.values()):
        raise ValueError("No matched frames for one or more requested drives")
    index = cache / "selection-index.json"
    write_json(
        index,
        {
            "provenance": {
                "source": "official KITTI depth selection, val_selection_cropped",
                "archive_sha256": sha256(archive_path),
                "evaluation_protocol": "local drive-disjoint split, not official benchmark",
                "split_drives": splits,
                "counts_by_drive": counts,
                "intrinsics_sha256": {r["id"]: r["intrinsics_sha256"] for r in records},
                "sc_k_verified": False,
            },
            "frames": records,
        },
    )
    return import_real(index, destination)


def prepare_from_config(path):
    """Прочитати TOML за path, вибрати HTTPS або локальний архів і підготувати selection."""
    with Path(path).open("rb") as stream:
        config = tomllib.load(stream)
    specification = config["source"]
    if specification["kind"] == "https":
        source = HttpArchive(dataset_url(specification["url_env"]))
    elif specification["kind"] == "local":
        source = LocalArchive(specification["path"])
    else:
        raise ValueError("Dataset source kind must be https or local")
    return prepare_selection(source, config["cache"], config["output"], config["splits"])
