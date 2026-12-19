"""Run fixed-checkpoint inference on the packaged KITTI frames and export actual results."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fusion3d.data.dataset import DepthDataset, load_manifest
from fusion3d.data.prepare import sha256, write_json
from fusion3d.geometry.camera import backproject
from fusion3d.inference import write_scene
from fusion3d.training.evaluation import load_model
from fusion3d.viz.render import save_depth


def event(label, **details):
    print(json.dumps({"label": label, **details}, ensure_ascii=False), flush=True)


def points_for_view(depth, image, K, mask):
    points = backproject(depth, K, mask)
    colors = image[mask]
    stride = max(1, int(np.ceil(len(points) / 12000)))
    return {
        "points": np.round(points[::stride], 3).tolist(),
        "colors": colors[::stride].tolist(),
        "total_points": len(points),
        "displayed_points": len(points[::stride]),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(2)
    bundle = args.bundle.resolve()
    specification = json.loads((bundle / "data/demo.json").read_text())
    manifest = bundle / "data/manifest.json"
    if sha256(manifest) != specification["manifest_sha256"]:
        raise ValueError("Packaged manifest differs from the trained model")
    record = load_manifest(
        manifest, verify_files=True, verify_frame_ids=set(specification["frames"])
    )
    records = {frame["id"]: frame for frame in record["frames"]}
    args.output.mkdir(parents=True, exist_ok=True)
    event("Вхідні файли та manifest перевірено", phase="validation", completed=0)
    models = {}
    checkpoints = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for variant in ("m0", "m1"):
        checkpoint = bundle / specification["weights"][variant]["file"]
        digest = sha256(checkpoint)
        if digest != specification["weights"][variant]["sha256"]:
            raise ValueError(f"Unexpected checkpoint: {variant}")
        model, _, identity = load_model(checkpoint, device)
        if identity["manifest_sha256"] != sha256(manifest) or identity["variant"] != variant:
            raise ValueError("Checkpoint identity differs from the demonstration")
        models[variant], checkpoints[variant] = model, digest
    dataset = DepthDataset(manifest, "fit", seed=0)
    fit_indices = {frame["id"]: i for i, frame in enumerate(dataset.frames)}
    frames, completed = [], 0
    for frame_id in specification["frames"]:
        frame = records[frame_id]
        sample = dataset[fit_indices[frame_id]]
        image = np.rint(sample["image"].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        inputs = [sample[key][None].to(device) for key in ("image", "sparse", "mask_in")]
        frame_output = args.output / frame_id.rsplit("_", 1)[-1]
        frame_output.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(frame_output / "input-rgb.png")
        save_depth(
            frame_output / "input-lidar.png",
            sample["sparse"][0].numpy() * 80,
            title="Sparse LiDAR (m)",
        )
        depths = {"target": sample["target"][0].numpy() * 80}
        for variant, model in models.items():
            event(
                f"Кадр {frame_id.rsplit('_', 1)[-1]} · {variant.upper()}: обчислення CNN",
                phase="inference",
                frame=frame_id,
                variant=variant,
                completed=completed,
            )
            depths[variant] = model(*inputs)[0, 0].cpu().numpy() * 80
            assert np.isfinite(depths[variant]).all() and np.all(depths[variant] >= 0)
            completed += 1
            event(
                f"Кадр {frame_id.rsplit('_', 1)[-1]} · {variant.upper()}: прогноз готовий",
                phase="export",
                frame=frame_id,
                variant=variant,
                completed=completed,
            )
        small = [value[..., :16, :24] for value in inputs]
        torch.testing.assert_close(
            models["m1"](*small), models["m1"](1 - small[0], small[1], small[2]), rtol=0, atol=0
        )
        common = np.logical_and.reduce(
            [np.isfinite(depth) & (depth >= 0.5) & (depth <= 80) for depth in depths.values()]
        )
        variants = {}
        for variant, depth in depths.items():
            run = frame_output / variant
            count = write_scene(
                run,
                sample,
                depth,
                frame,
                {
                    "source": variant,
                    "purpose": "submission_demo_preview",
                    "metric_3d_accepted": False,
                    "training_executed": False,
                    "manifest_sha256": sha256(manifest),
                    "checkpoint_sha256": checkpoints.get(variant),
                },
            )
            full_mask = np.isfinite(depth) & (depth >= 0.5) & (depth <= 80)
            write_json(
                run / "points-full.json", points_for_view(depth, image, frame["K"], full_mask)
            )
            write_json(
                run / "points-supported.json", points_for_view(depth, image, frame["K"], common)
            )
            variants[variant] = {
                "points": count,
                "directory": str(run.relative_to(bundle)),
                "cloud_sha256": sha256(run / "cloud.ply"),
            }
        frames.append(
            {
                "id": frame_id,
                "directory": str(frame_output.relative_to(bundle)),
                "variants": variants,
                "common_support_pixels": int(common.sum()),
            }
        )
    summary = {
        "frames": frames,
        "checkpoints": checkpoints,
        "manifest_sha256": sha256(manifest),
        "elapsed_seconds": time.perf_counter() - started,
        "device": str(device),
        "training_executed": False,
        "metric_3d_accepted": False,
        "checks": {
            "checkpoint_hashes": True,
            "input_file_hashes": True,
            "finite_nonnegative_predictions": True,
            "m1_rgb_isolation": True,
        },
    }
    write_json(args.output / "summary.json", summary)
    event(
        "Обробку трьох кадрів завершено",
        phase="complete",
        completed=6,
        summary=str((args.output / "summary.json").relative_to(bundle)),
    )


if __name__ == "__main__":
    main()
