"""Порівняння CNN та інтерполяції на тих самих dev/test-пікселях."""

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from fusion3d.data.dataset import load_manifest, make_dataset
from fusion3d.evaluation.baselines import interpolate
from fusion3d.evaluation.metrics import DepthMetrics, DistanceMetrics
from fusion3d.inference.runtime import prepare_device, synchronize
from fusion3d.report.figures import save_panel
from fusion3d.training.checkpoint import load_model
from fusion3d.utils.files import sha256, write_json
from fusion3d.utils.tensors import move_batch


def compare(m0_path, split, output, manifest=None):
    """Завантажити M0 та оцінити його разом із B1/B2 на split.

    m0_path – checkpoint; manifest за потреби замінює шлях із checkpoint,
    але його SHA-256 має збігатися з навчальним. Пристрій вибирається
    автоматично. Записує результати в output і повертає їхній словник.
    """
    device = prepare_device("auto")
    m0, config, identity = load_model(m0_path, device)
    models = {"M0": m0}
    if manifest:
        config = replace(config, manifest=manifest)
    if sha256(config.manifest) != identity["manifest_sha256"]:
        raise ValueError("Manifest changed since training")
    return evaluate_methods(config, split, output, models, device)


@torch.inference_mode()
def evaluate_methods(config, split, output, models, device):
    """Оцінити передані models та інтерполяцію на всіх кадрах dev або test.

    config задає дані, device – пристрій CNN. Для кожного методу накопичує
    MAE/RMSE на held і mask_t, метрики за відстанню та час обчислення.
    Пише metrics.json і рисунки першого кадру в новий output; повертає
    словник результатів. inference_mode вимикає побудову графа градієнтів.
    """
    if split not in {"dev", "test"}:
        raise ValueError("Evaluation requires dev or test")
    output = Path(output)
    if (output / "metrics.json").exists():
        raise ValueError("Use a new output directory")
    load_manifest(config.manifest, verify_files=True, verify_split=split)
    loader = DataLoader(make_dataset(config, split), batch_size=1)
    metrics = {
        name: {mask: DepthMetrics() for mask in ("held", "mask_t")}
        for name in ("B1", "B2", *models)
    }
    distances = {name: DistanceMetrics() for name in metrics}
    timing = dict.fromkeys(metrics, 0.0)
    ids, fallback = [], 0
    for index, batch in enumerate(loader):
        sparse = batch["sparse"][0, 0].numpy()
        outputs = {}
        for name, linear in (("B1", False), ("B2", True)):
            start = time.perf_counter()
            depth, used_fallback = interpolate(sparse, linear=linear)
            timing[name] += time.perf_counter() - start
            fallback += int(linear and used_fallback)
            outputs[name] = torch.from_numpy(depth)[None, None].to(device)
        ids.append(batch["id"][0])
        batch = move_batch(batch, device)
        for name, model in models.items():
            synchronize(device)
            start = time.perf_counter()
            outputs[name] = model(batch["image"], batch["sparse"], batch["mask_in"])
            synchronize(device)
            timing[name] += time.perf_counter() - start
        for name, depth in outputs.items():
            for mask, accumulator in metrics[name].items():
                accumulator.update(depth, batch["target"], batch[mask])
            distances[name].update(depth, batch["target"], batch["held"])
            if index == 0:
                output.mkdir(parents=True, exist_ok=True)
                rgb = np.rint(batch["image"][0].cpu().numpy().transpose(1, 2, 0) * 255).astype(
                    np.uint8
                )
                save_panel(
                    output / f"{name}.png",
                    rgb,
                    sparse * 80,
                    depth[0, 0].cpu().numpy() * 80,
                    batch["target"][0, 0].cpu().numpy() * 80,
                    prediction_title=f"{name} depth (m)",
                )
    result = {
        "split": split,
        "frames": ids,
        "manifest_sha256": sha256(config.manifest),
        "b2_fallback_frames": fallback,
        "seconds_by_method": timing,
        "metrics": {
            name: {mask: item.result() for mask, item in masks.items()}
            for name, masks in metrics.items()
        },
        "distance_bins_held": {name: item.result() for name, item in distances.items()},
    }
    write_json(output / "metrics.json", result)
    return result
