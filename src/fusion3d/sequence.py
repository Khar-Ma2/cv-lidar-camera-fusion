"""Run the trained CNN independently on consecutive RGB/LiDAR frames."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from fusion3d.data.prepare import sha256, write_json
from fusion3d.training.evaluation import load_model


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA недоступна")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Каталог результатів має бути порожнім")
    args.output.mkdir(parents=True, exist_ok=True)
    specification = json.loads((args.input / "sequence.json").read_text())
    model, _, identity = load_model(args.checkpoint, device)
    if identity["variant"] != "m0":
        raise ValueError("Для цієї демонстрації потрібен checkpoint M0")
    print(
        f"Пристрій: {device}; "
        f"{torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}",
        flush=True,
    )
    print(f"Вхід: RGB + LiDAR; кадрів: {len(specification['frames'])}; ваги фіксовані", flush=True)
    measurements = []
    for index, record in enumerate(specification["frames"]):
        path = args.input / record["file"]
        if sha256(path) != record["sha256"]:
            raise ValueError(f"Змінився вхідний кадр: {path}")
        with np.load(path) as data:
            image = data["image"].astype(np.float32).transpose(2, 0, 1) / 255
            sparse = data["sparse"]
        valid = np.isfinite(sparse) & (sparse > 0) & (sparse <= 80)
        sparse = np.where(valid, sparse, 0).astype(np.float32) / 80
        inputs = [
            torch.from_numpy(value).unsqueeze(0).to(device)
            for value in (image, sparse[None], valid[None].astype(np.float32))
        ]
        if index == 0:
            for _ in range(2):
                model(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        tick = time.perf_counter()
        prediction = model(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - tick
        depth = prediction[0, 0].cpu().numpy() * 80
        if not np.isfinite(depth).all() or np.any(depth < 0):
            raise ValueError("Недійсний прогноз глибини")
        np.savez_compressed(args.output / record["file"], depth=depth)
        measurements.append(elapsed)
        print(
            f"Кадр {record['id']} ({index + 1}/{len(specification['frames'])}): "
            f"CNN {elapsed * 1000:.1f} мс",
            flush=True,
        )
    write_json(
        args.output / "summary.json",
        {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch": torch.__version__,
            "checkpoint_sha256": sha256(args.checkpoint),
            "sequence_sha256": sha256(args.input / "sequence.json"),
            "frames": specification["frames"],
            "forward_seconds": measurements,
            "median_forward_ms": float(np.median(measurements) * 1000),
            "training_executed": False,
        },
    )
    print(f"Готово: {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/demo-sequence"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("outputs/submission/weights/m0-best.pt")
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/video-sequence"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
