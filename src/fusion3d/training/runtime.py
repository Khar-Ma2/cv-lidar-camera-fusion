"""Run metadata, checkpoint I/O and device checks."""

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
from pathlib import Path

import numpy as np
import torch

from fusion3d.data.dataset import DepthDataset, load_manifest
from fusion3d.data.prepare import sha256
from fusion3d.data.sampler import SparseSampler


def seed_everything(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU; CPU training is disabled")
    device = torch.device("cuda")
    # Execute a convolution to detect incompatible wheels/drivers before creating a run.
    with torch.inference_mode():
        layer = torch.nn.Conv2d(1, 1, 3).to(device)
        layer(torch.ones(1, 1, 8, 8, device=device))
        torch.cuda.synchronize()
    return device


def preflight(config, *, gpu=True):
    manifest = load_manifest(config.manifest, verify_files=True)
    digest = sha256(config.manifest)
    if not config.development:
        if not config.evidence:
            raise ValueError(
                "Final runs require an evidence JSON; use development=true for development"
            )
        evidence_path = Path(config.evidence)
        evidence = json.loads(evidence_path.read_text())
        if evidence.get("manifest_sha256") != digest:
            raise ValueError("Evidence does not refer to this manifest")
        required = (
            "depth_origin",
            "depth_units",
            "camera_z",
            "rgb_alignment",
            "calibration",
            "crop",
            "sc_k",
        )
        if not all(
            isinstance(evidence.get(key), str) and evidence[key].strip() for key in required
        ):
            raise ValueError("Evidence must document origin, units, geometry and SC-K")
        artifacts = evidence.get("artifacts", [])
        if not artifacts:
            raise ValueError("Evidence must include checked calibration/reprojection artifacts")
        for item in artifacts:
            if sha256(evidence_path.parent / item["file"]) != item["sha256"]:
                raise ValueError("Evidence artifact checksum mismatch")
    sampler = SparseSampler(config.sampler_mode, config.sampler_rows, config.sampler_probability)
    for split in ("fit", "dev", "test"):
        dataset = DepthDataset(config.manifest, split, seed=config.seed, sampler=sampler)
        for index in range(len(dataset)):
            sample = dataset[index]
            height, width = sample["target"].shape[-2:]
            if height % 8 or width % 8:
                raise ValueError(f"Frame dimensions must be divisible by 8: {sample['id']}")
            if split == "fit" and (height < config.crop[0] or width < config.crop[1]):
                raise ValueError(f"Training crop exceeds frame dimensions: {sample['id']}")
            if not sample["mask_in"].any():
                raise ValueError(f"No sparse input: {sample['id']}")
            if split != "fit" and not sample["held"].any():
                raise ValueError(f"No held-out pixels: {sample['id']}; review the sampler or data")
    if gpu:
        require_cuda()
    return manifest


def code_digest():
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def environment():
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = "unavailable", None
    return {
        "code_sha256": code_digest(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in (
                "torch",
                "numpy",
                "scipy",
                "pillow",
                "pyarrow",
                "huggingface-hub",
                "matplotlib",
                "sympy",
                "tqdm",
            )
        },
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "revision": revision,
        "dirty": dirty,
        "threads": torch.get_num_threads(),
        "cublas_workspace_config": os.getenv("CUBLAS_WORKSPACE_CONFIG"),
    }


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


def save_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


class StopFlag:
    """Defer SIGTERM/SIGINT until the current optimizer step is complete."""

    def __init__(self):
        self.requested = False
        self.previous = {}

    def __enter__(self):
        import signal

        def request_stop(signum, frame):
            self.requested = True

        for signum in (signal.SIGTERM, signal.SIGINT):
            self.previous[signum] = signal.signal(signum, request_stop)
        return self

    def __exit__(self, *exc):
        import signal

        for signum, handler in self.previous.items():
            signal.signal(signum, handler)


@torch.inference_mode()
def check_model_inputs(config):
    """Exercise both input sizes on CPU with gradients disabled; never update weights."""
    from fusion3d.models.multiscale import build_model
    from fusion3d.training.engine import make_dataset

    torch.set_num_threads(config.threads)
    results = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        for variant in ("m0", "m1", "rgb") if config.architecture == "multiscale" else ("m0", "m1"):
            model = build_model(variant, config.architecture).eval()
            measurements = []
            for split in ("fit", "dev"):
                sample = make_dataset(config, split)[0]
                inputs = [sample[key][None] for key in ("image", "sparse", "mask_in")]
                prediction = model(*inputs)
                if prediction.shape != inputs[1].shape or not torch.isfinite(prediction).all():
                    raise ValueError(f"Invalid model output for {variant}/{split}")
                measurements.append(
                    {
                        "split": split,
                        "shape": list(prediction.shape),
                        "min_m": float(prediction.min()) * 80,
                        "max_m": float(prediction.max()) * 80,
                    }
                )
            results[variant] = {
                "parameters": sum(value.numel() for value in model.parameters()),
                "samples": measurements,
            }
    return {"device": "cpu", "gradients_enabled": False, "models": results}
