"""Run fixed-checkpoint depth completion with selectable frames, exports and timing."""

import argparse
import json
import os
import platform
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fusion3d.data.dataset import DepthDataset, load_manifest
from fusion3d.data.prepare import sha256, write_json
from fusion3d.inference import write_scene
from fusion3d.training.evaluation import load_model
from fusion3d.viz.render import save_depth


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Потрібне ціле число не менше 1")
    return number


def nonnegative(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("Потрібне ціле число не менше 0")
    return number


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--bundle",
        type=Path,
        default=Path("outputs/submission"),
        help="Комплект із data/demo.json та weights/",
    )
    result.add_argument(
        "--output",
        type=Path,
        help="Типово новий BUNDLE/demo-output/run-TIMESTAMP; каталог має бути порожнім",
    )
    result.add_argument(
        "--model",
        choices=("m0", "m1", "both"),
        default="m0",
        help="RGB+LiDAR, LiDAR або обидві моделі (типово: m0)",
    )
    result.add_argument(
        "--frames", default="all", help="all або номери/повні ID кадрів через кому, наприклад 5,225"
    )
    result.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    result.add_argument("--threads", type=positive, default=4, help="CPU-потоки PyTorch")
    result.add_argument(
        "--exports",
        default="depth,images",
        help="depth,images,cloud,views через кому або all; типово depth,images",
    )
    result.add_argument(
        "--warmup",
        type=nonnegative,
        default=0,
        help="Прогрівні forward для кожної моделі перед замірами",
    )
    result.add_argument(
        "--repeat", type=positive, default=1, help="Число вимірюваних forward на кадр; без навчання"
    )
    result.add_argument(
        "--show",
        action="store_true",
        help="Відкрити PNG-результат у стандартному переглядачі після завершення",
    )
    return result


def select_frames(available, requested):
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


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def run(args):
    started = time.perf_counter()
    torch.set_num_threads(args.threads)
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA недоступна; вибери cpu або встанови CUDA-збірку на GPU-сервері")
    exports = (
        {"depth", "images", "cloud", "views"}
        if args.exports == "all"
        else set(value.strip() for value in args.exports.split(","))
    )
    if not exports or not exports <= {"depth", "images", "cloud", "views"}:
        raise ValueError("--exports: дозволені depth,images,cloud,views або all")
    if args.show and (
        not exports & {"images", "views"}
        or not shutil.which("xdg-open")
        or not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    ):
        raise ValueError("--show потребує images/views, xdg-open та графічного середовища")
    bundle = args.bundle.resolve()
    output = (
        args.output or bundle / "demo-output" / datetime.now().strftime("run-%Y%m%d-%H%M%S-%f")
    ).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Каталог результатів не порожній: {output}; вибери інший --output")
    specification = json.loads((bundle / "data/demo.json").read_text())
    frame_ids = select_frames(specification["frames"], args.frames)
    manifest = bundle / "data/manifest.json"
    digest = sha256(manifest)
    if digest != specification["manifest_sha256"]:
        raise ValueError("Manifest відрізняється від запису навчання")
    record = load_manifest(manifest, verify_files=True, verify_frame_ids=set(frame_ids))
    records = {frame["id"]: frame for frame in record["frames"]}
    models, checkpoints = {}, {}
    variants = ("m0", "m1") if args.model == "both" else (args.model,)
    for variant in variants:
        checkpoint = bundle / specification["weights"][variant]["file"]
        checkpoints[variant] = sha256(checkpoint)
        if checkpoints[variant] != specification["weights"][variant]["sha256"]:
            raise ValueError(f"Неправильний SHA-256 ваг {variant}")
        model, _, identity = load_model(checkpoint, device)
        if identity["manifest_sha256"] != digest or identity["variant"] != variant:
            raise ValueError("Checkpoint не відповідає manifest або моделі")
        models[variant] = model
    setup_seconds = time.perf_counter() - started
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print(
        f"Пристрій: {device}; CPU-потоки: {args.threads}; моделі: {', '.join(variants)}", flush=True
    )
    dataset = DepthDataset(manifest, "fit", seed=0)
    indices = {frame["id"]: index for index, frame in enumerate(dataset.frames)}
    frames, latency = [], {variant: [] for variant in variants}
    for frame_index, frame_id in enumerate(frame_ids):
        loading = time.perf_counter()
        sample = dataset[indices[frame_id]]
        image = np.rint(sample["image"].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        inputs = [sample[key][None].to(device) for key in ("image", "sparse", "mask_in")]
        synchronize(device)
        data_seconds = time.perf_counter() - loading
        frame = records[frame_id]
        directory = output / frame_id.rsplit("_", 1)[-1]
        directory.mkdir(parents=True, exist_ok=True)
        input_export_started = time.perf_counter()
        if "images" in exports:
            Image.fromarray(image).save(directory / "input-rgb.png")
            save_depth(
                directory / "input-lidar.png",
                sample["sparse"][0].numpy() * 80,
                title="Sparse LiDAR (m)",
            )
        input_export_seconds = time.perf_counter() - input_export_started
        predictions, frame_variants = {}, {}
        for variant, model in models.items():
            warmup_started = time.perf_counter()
            if frame_index == 0:
                for _ in range(args.warmup):
                    model(*inputs)
                synchronize(device)
            warmup_seconds = time.perf_counter() - warmup_started
            samples = []
            for _ in range(args.repeat):
                synchronize(device)
                tick = time.perf_counter()
                prediction = model(*inputs)
                synchronize(device)
                samples.append(time.perf_counter() - tick)
            latency[variant].extend(samples)
            tick = time.perf_counter()
            predictions[variant] = prediction[0, 0].cpu().numpy() * 80
            transfer_seconds = time.perf_counter() - tick
            if not np.isfinite(predictions[variant]).all() or np.any(predictions[variant] < 0):
                raise ValueError("Прогноз містить недійсну глибину")
            frame_variants[variant] = {
                "forward_seconds": samples,
                "output_transfer_seconds": transfer_seconds,
                "warmup_seconds": warmup_seconds,
            }
        for variant, depth in predictions.items():
            destination = directory / variant
            stages = {}
            tick = time.perf_counter()
            count = write_scene(
                destination,
                sample,
                depth,
                frame,
                {
                    "source": variant,
                    "manifest_sha256": digest,
                    "checkpoint_sha256": checkpoints.get(variant),
                    "exports": sorted(exports),
                },
                exports=exports,
                max_points=100000,
                timings=stages,
            )
            frame_variants[variant].update(
                directory=str(destination.relative_to(output)),
                valid_depth_pixels=count,
                export_seconds=time.perf_counter() - tick,
                export_stages_seconds=stages,
            )
            if "cloud" in exports:
                frame_variants[variant]["cloud_sha256"] = sha256(destination / "cloud.ply")
            timings = frame_variants[variant]
            median = float(np.median(timings["forward_seconds"])) if variant in models else 0.0
            print(
                f"Кадр {directory.name} · {variant.upper()}: CNN {median:.3f} с; "
                f"експорт {timings['export_seconds']:.3f} с",
                flush=True,
            )
        frames.append(
            {
                "id": frame_id,
                "shape": list(prediction.shape[-2:]),
                "data_seconds": data_seconds,
                "input_export_seconds": input_export_seconds,
                "variants": frame_variants,
            }
        )
    statistics = {}
    for variant, times in latency.items():
        values = np.asarray(times, dtype=np.float64)
        statistics[variant] = {
            "samples": len(values),
            "median_ms": float(np.median(values) * 1000),
            "p95_ms": float(np.percentile(values, 95) * 1000),
            "forward_only_fps": float(np.divide(1.0, np.mean(values))),
            "seconds": values.tolist(),
        }
    result = {
        "frames": frames,
        "checkpoints": checkpoints,
        "manifest_sha256": digest,
        "elapsed_seconds": time.perf_counter() - started,
        "setup_seconds": setup_seconds,
        "device": str(device),
        "precision": "float32; TF32 disabled",
        "threads": args.threads,
        "exports": sorted(exports),
        "warmup": args.warmup,
        "repeat": args.repeat,
        "inference": statistics,
        "training_executed": False,
        "options": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cpu": platform.processor(),
        },
        "timing_scope": "Forward includes synchronized model calls only; excludes imports, "
        "load/transfer/export and warmup. Elapsed starts after imports.",
    }
    if device.type == "cuda":
        result["gpu"] = torch.cuda.get_device_name(device)
        result["peak_memory_mib"] = float(
            np.float64(torch.cuda.max_memory_allocated(device)) / 1024**2
        )
    write_json(output / "summary.json", result)
    for variant, stats in statistics.items():
        print(
            f"{variant.upper()}: CNN median {stats['median_ms']:.1f} мс; "
            f"p95 {stats['p95_ms']:.1f} мс; forward-only {stats['forward_only_fps']:.2f} FPS"
        )
    print(f"Результати: {output}", flush=True)
    if args.show:
        first = output / frames[0]["variants"][variants[0]]["directory"]
        picture = first / ("cloud-comparison.png" if "views" in exports else "panel.png")
        subprocess.Popen(
            ["xdg-open", str(picture)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
    return result


def main():
    arguments = parser()
    args = arguments.parse_args()
    try:
        run(args)
    except (ValueError, FileNotFoundError) as error:
        arguments.error(str(error))


if __name__ == "__main__":
    main()
