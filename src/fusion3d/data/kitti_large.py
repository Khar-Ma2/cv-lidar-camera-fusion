"""Збалансована навчальна вибірка KITTI зі збереженням dev/test-поїздок."""

import hashlib
import io
import re
import shutil
import tomllib
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from fusion3d.data.dataset import load_manifest
from fusion3d.data.sources import HttpArchive, dataset_url
from fusion3d.utils.files import sha256, write_json


def choose_frames(names, excluded, count, per_drive, *, max_drives=20, min_frames=250):
    """Вибрати count навчальних кадрів із ZIP-переліку рівномірно за поїздками.

    excluded містить dev/test-поїздки. per_drive обмежує внесок однієї
    поїздки, max_drives – кількість поїздок, min_frames – мінімальну їх
    довжину. Повертає словник «поїздка → імена ZIP-файлів»; за нестачі
    кадрів піднімає ValueError. Вибір детермінований.
    """
    groups = defaultdict(list)
    pattern = re.compile(
        r"train/(?P<drive>\d{4}_\d{2}_\d{2}_drive_\d{4}_sync)/"
        r"proj_depth/groundtruth/image_02/(?P<frame>\d+)\.png"
    )
    for name in names:
        match = pattern.fullmatch(name)
        if match and match["drive"] not in excluded:
            groups[match["drive"]].append(name)
    eligible_drives = sorted(drive for drive, values in groups.items() if len(values) >= min_frames)
    indices = np.linspace(
        0, len(eligible_drives) - 1, min(max_drives, len(eligible_drives)), dtype=int
    )
    groups = {eligible_drives[index]: groups[eligible_drives[index]] for index in indices}
    selected = {}
    for drive, values in sorted(groups.items()):
        values = sorted(values)
        indices = np.linspace(0, len(values) - 1, min(per_drive, len(values)), dtype=int)
        selected[drive] = [values[index] for index in indices]
    # Розподіляємо кадри між поїздками, щоб перша довга поїздка не заповнила вибірку.
    budgets = dict.fromkeys(selected, 0)
    for _ in range(count):
        eligible = [drive for drive in selected if budgets[drive] < len(selected[drive])]
        if not eligible:
            raise ValueError("Insufficient eligible training frames")
        drive = min(eligible, key=lambda item: (budgets[item], item))
        budgets[drive] += 1
    result = {}
    for drive, budget in budgets.items():
        values = sorted(groups[drive])
        indices = np.linspace(0, len(values) - 1, budget, dtype=int) if budget else []
        if budget:
            result[drive] = [values[index] for index in indices]
    return result


def camera_matrix(archive, date):
    """Прочитати K [3,3] камери 02 із калібрувального ZIP за датою date."""
    text = archive.read(f"{date}/calib_cam_to_cam.txt").decode()
    lines = dict(line.split(":", 1) for line in text.splitlines() if ":" in line)
    projection = np.fromstring(lines["P_rect_02"], sep=" ").reshape(3, 4)
    return projection[:, :3]


def prepare_large(config_path):
    """Підготувати більшу вибірку KITTI за TOML-конфігурацією.

    Завантажує архіви через кеш, залишає dev/test із reference_manifest
    та додає збалансовані fit-поїздки. RGB, LiDAR і еталон обрізаються
    узгоджено з корекцією K. Записує NPZ і manifest із походженням;
    повертає manifest. Адреси читаються з локальних змінних середовища.
    """
    with Path(config_path).open("rb") as stream:
        config = tomllib.load(stream)
    output, cache = Path(config["output"]), Path(config["cache"])
    output.mkdir(parents=True, exist_ok=True)
    config_hash = sha256(config_path)
    if (output / "manifest.json").exists():
        manifest = load_manifest(output / "manifest.json", verify_files=True)
        if manifest["provenance"].get("source_config_sha256") != config_hash:
            raise ValueError("Prepared large dataset belongs to another configuration")
        return manifest
    reference_path = Path(config["reference_manifest"])
    reference = load_manifest(reference_path, verify_files=True)
    held = [frame for frame in reference["frames"] if frame["split"] != "fit"]
    excluded = {frame["drive"] for frame in held}
    sources = {name: dataset_url(variable) for name, variable in config["source_env"].items()}

    def acquire(name):
        """Отримати архів заданого типу в окремому підкаталозі кешу."""
        return HttpArchive(sources[name]).materialize(cache / name)

    print("Downloading annotated depth and projected LiDAR archives", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = dict(
            zip(
                ("annotated", "velodyne"), pool.map(acquire, ("annotated", "velodyne")), strict=True
            )
        )
    frames = []
    height, width = config["crop"]
    with (
        zipfile.ZipFile(paths["annotated"]) as targets,
        zipfile.ZipFile(paths["velodyne"]) as scans,
    ):
        selected = choose_frames(
            targets.namelist(),
            excluded,
            config["frames"],
            config["max_per_drive"],
            max_drives=config["max_drives"],
            min_frames=config["min_frames_per_drive"],
        )
        write_json(
            output / "selection.json", {"drives": selected, "excluded_drives": sorted(excluded)}
        )
        matrices = {}
        for drive, members in selected.items():
            date, recording = drive[:10], drive.removesuffix("_sync")
            if date not in matrices:
                path = HttpArchive(sources["calibration_template"].format(date=date)).materialize(
                    cache / date
                )
                with zipfile.ZipFile(path) as calibration:
                    matrices[date] = camera_matrix(calibration, date)
            url = sources["raw_template"].format(recording=recording, drive=drive)
            path = HttpArchive(url).materialize(cache / drive)
            print(f"Importing {drive}: {len(members)} evenly spaced frames", flush=True)
            with zipfile.ZipFile(path) as images:
                for member in members:
                    stem = Path(member).stem
                    identity = f"{drive}_image_02_{stem}"
                    relative = f"frames/{identity}.npz"
                    destination = output / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    image_name = f"{date}/{drive}/image_02/data/{stem}.png"
                    scan_name = member.replace("/groundtruth/", "/velodyne_raw/")
                    payloads = {
                        "image": images.read(image_name),
                        "target": targets.read(member),
                        "sparse": scans.read(scan_name),
                    }
                    arrays = {}
                    for key, payload in payloads.items():
                        with Image.open(io.BytesIO(payload)) as picture:
                            arrays[key] = np.asarray(
                                picture.convert("RGB") if key == "image" else picture
                            )
                    shape = arrays["target"].shape
                    if arrays["image"].shape != (*shape, 3) or arrays["sparse"].shape != shape:
                        raise ValueError(f"Unaligned source shapes: {identity}")
                    top, left = shape[0] - height, (shape[1] - width) // 2
                    if top < 0 or left < 0:
                        raise ValueError(f"Source smaller than crop: {identity}")
                    for key, value in arrays.items():
                        value = value[top : top + height, left : left + width]
                        if key != "image":
                            if value.dtype != np.uint16:
                                raise ValueError(f"Expected uint16 depth: {identity}")
                            value = value.astype(np.float32) / 256
                        arrays[key] = value
                    np.savez_compressed(destination, **arrays)
                    matrix = matrices[date].copy()
                    matrix[0, 2] -= left
                    matrix[1, 2] -= top
                    frames.append(
                        {
                            "id": identity,
                            "drive": drive,
                            "camera": "02",
                            "split": "fit",
                            "file": relative,
                            "sha256": sha256(destination),
                            "K": matrix.tolist(),
                            "source_sha256": {
                                key: hashlib.sha256(value).hexdigest()
                                for key, value in payloads.items()
                            },
                        }
                    )
            write_json(output / "fit-progress.json", {"frames": frames})
    for frame in held:
        destination = output / frame["file"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(reference_path.parent / frame["file"], destination)
        frames.append(frame)
    manifest = {
        "version": 1,
        "kind": "real",
        "depth_scale": 80.0,
        "index_sha256": sha256(output / "selection.json"),
        "frames": frames,
        "provenance": {
            "source": "Official KITTI train depth + synchronized raw RGB",
            "source_config_sha256": config_hash,
            "reference_manifest_sha256": sha256(reference_path),
            "excluded_drives": sorted(excluded),
            "crop": "bottom center 352x1216; corresponding principal-point shift",
            "archive_receipts": "kitti-large-cache/*/download.json",
            "evaluation_protocol": "local drive-disjoint split, unchanged dev/test",
        },
    }
    write_json(output / "pending.json", manifest)
    load_manifest(output / "pending.json", verify_files=True)
    (output / "pending.json").replace(output / "manifest.json")
    print(f"Prepared {config['frames']} fit frames; dev/test copied byte-for-byte", flush=True)
    return manifest
