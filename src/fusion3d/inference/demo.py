"""Прогноз готової CNN для вибраних кадрів KITTI та експорт результатів."""

import argparse
import json
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fusion3d.data.dataset import DepthDataset, load_manifest
from fusion3d.inference.export import write_scene
from fusion3d.inference.runtime import prepare_device, synchronize
from fusion3d.report.figures import save_depth
from fusion3d.training.checkpoint import load_model
from fusion3d.utils.files import sha256, write_json


def parser():
    """Створити CLI-парсер шляхів, кадрів, пристрою, форматів експорту та замірів часу."""
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--bundle", type=Path, default=Path("outputs/submission"))
    result.add_argument(
        "--output", type=Path, help="Порожній каталог; типово новий каталог у bundle"
    )
    result.add_argument("--frames", default="all", help="all або номери/ID кадрів через кому")
    result.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    result.add_argument("--threads", type=int, default=4)
    result.add_argument(
        "--exports", default="depth,images", help="depth,images,cloud,views або all"
    )
    result.add_argument("--warmup", type=int, default=0)
    result.add_argument("--repeat", type=int, default=1)
    result.add_argument("--show", action="store_true", help="Відкрити PNG стандартним переглядачем")
    return result


def select_frames(available, requested):
    """Вибрати ID із available за рядком requested.

    Приймає all або список повних ID чи номерів кадрів через кому.
    Повертає список ID у заданому порядку; відхиляє невідомі,
    неоднозначні та повторні кадри.
    """
    if requested == "all":
        return available
    selected = []
    for value in requested.split(","):
        value = value.strip()
        matches = [
            frame
            for frame in available
            if frame == value or (value.isdigit() and frame.rsplit("_", 1)[-1] == value.zfill(10))
        ]
        if len(matches) != 1 or matches[0] in selected:
            raise ValueError(f"Невідомий або повторний кадр: {value}")
        selected.append(matches[0])
    return selected


@torch.inference_mode()
def run(args):
    """Виконати консольну демонстрацію з параметрами argparse у args.

    Перевіряє комплект, хеші даних і ваг, виконує прогрів та прямі проходи
    готової CNN, експортує вибрані формати. Час CNN вимірюється окремо
    від експорту з синхронізацією CUDA. Записує summary.json у новий
    каталог і за --show відкриває рисунок стандартним переглядачем.
    Повертає словник підсумку з метаданими, шляхами й замірами часу.
    """
    if args.threads < 1 or args.repeat < 1 or args.warmup < 0:
        raise ValueError("threads/repeat мають бути додатними, warmup – невід’ємним")
    device = prepare_device(args.device, args.threads)
    exports = (
        {"depth", "images", "cloud", "views"}
        if args.exports == "all"
        else set(args.exports.split(","))
    )
    if not exports or not exports <= {"depth", "images", "cloud", "views"}:
        raise ValueError("Невідомий формат експорту")
    if args.show and (
        not exports & {"images", "views"}
        or not shutil.which("xdg-open")
        or not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))
    ):
        raise ValueError("--show потребує images/views і графічного середовища з xdg-open")
    bundle = args.bundle.resolve()
    output = args.output or bundle / "demo-output" / datetime.now().strftime("run-%Y%m%d-%H%M%S-%f")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Каталог результатів має бути порожнім")
    started = time.perf_counter()
    specification = json.loads((bundle / "data/demo.json").read_text())
    frame_ids = select_frames(specification["frames"], args.frames)
    manifest = bundle / "data/manifest.json"
    digest = sha256(manifest)
    if digest != specification["manifest_sha256"]:
        raise ValueError("Manifest відрізняється від запису навчання")
    record = load_manifest(manifest, verify_files=True, verify_frame_ids=frame_ids)
    records = {frame["id"]: frame for frame in record["frames"]}
    variants = ("m0",)
    models, checkpoints = {}, {}
    for variant in variants:
        weight = specification["weights"][variant]
        path = bundle / weight["file"]
        checkpoints[variant] = sha256(path)
        if checkpoints[variant] != weight["sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
        model, _, identity = load_model(path, device)
        if identity["manifest_sha256"] != digest or identity["variant"] != variant:
            raise ValueError("Checkpoint не відповідає даним або моделі")
        models[variant] = model
    dataset = DepthDataset(manifest, "fit")
    indices = {frame["id"]: i for i, frame in enumerate(dataset.frames)}
    latency = {name: [] for name in variants}
    frames = []
    print(f"Пристрій: {device}; модель: {', '.join(variants)}", flush=True)
    for index, frame_id in enumerate(frame_ids):
        sample = dataset[indices[frame_id]]
        inputs = [sample[key][None].to(device) for key in ("image", "sparse", "mask_in")]
        directory = output / frame_id.rsplit("_", 1)[-1]
        directory.mkdir(parents=True)
        if "images" in exports:
            rgb = np.rint(sample["image"].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            Image.fromarray(rgb).save(directory / "input-rgb.png")
            save_depth(directory / "input-lidar.png", sample["sparse"][0].numpy() * 80)
        results = {}
        for variant, model in models.items():
            if index == 0:
                for _ in range(args.warmup):
                    model(*inputs)
            times = []
            for _ in range(args.repeat):
                synchronize(device)
                tick = time.perf_counter()
                prediction = model(*inputs)
                synchronize(device)
                times.append(time.perf_counter() - tick)
            latency[variant].extend(times)
            depth = prediction[0, 0].cpu().numpy() * 80
            destination = directory / variant
            tick = time.perf_counter()
            write_scene(
                destination,
                sample,
                depth,
                records[frame_id],
                {"source": variant, "checkpoint_sha256": checkpoints[variant]},
                exports=exports,
                max_points=100000,
            )
            results[variant] = {
                "directory": str(destination.relative_to(output)),
                "forward_seconds": times,
                "export_seconds": time.perf_counter() - tick,
            }
            print(
                f"Кадр {directory.name} · {variant.upper()}: CNN {np.median(times) * 1000:.1f} мс",
                flush=True,
            )
        frames.append({"id": frame_id, "variants": results})
    statistics = {
        variant: {
            "samples": len(times),
            "median_ms": float(np.median(times) * 1000),
            "p95_ms": float(np.percentile(times, 95) * 1000),
            "forward_only_fps": float(1 / np.mean(times)),
            "seconds": times,
        }
        for variant, times in latency.items()
    }
    result = {
        "frames": frames,
        "inference": statistics,
        "checkpoints": checkpoints,
        "manifest_sha256": digest,
        "device": str(device),
        "torch": torch.__version__,
        "precision": "float32; TF32 disabled",
        "exports": sorted(exports),
        "warmup": args.warmup,
        "repeat": args.repeat,
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_json(output / "summary.json", result)
    print(f"Результати: {output}", flush=True)
    if args.show:
        picture = output / frames[0]["variants"][variants[0]]["directory"]
        picture /= "cloud-comparison.png" if "views" in exports else "panel.png"
        subprocess.Popen(
            ["xdg-open", str(picture)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
    return result


def main():
    """Розібрати CLI та виконати демонстрацію, повідомивши користувачу про помилки."""
    arguments = parser()
    try:
        run(arguments.parse_args())
    except (OSError, ValueError) as error:
        arguments.error(str(error))


if __name__ == "__main__":
    main()
