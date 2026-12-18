"""Evaluate the fixed final pair on test, without training or checkpoint selection."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from fusion3d.config import load_config
from fusion3d.data.dataset import load_manifest
from fusion3d.data.prepare import sha256
from fusion3d.data.restore import reconcile_manifest
from fusion3d.storage import load_store
from fusion3d.training.evaluation import compare
from fusion3d.training.runtime import code_digest, require_cuda

REVISION = "9394f2702d5fd6046d3219954e457fe0457cec68"
EXPECTED_WEIGHTS = {
    "M0": "824bcba408d946b8e0f4fc466c8b1dbba701cb3db8b7d26dcfa12e01490b01f6",
    "M1": "4007b758be82e62e8d89cfc17fd3e8f9f39155242822482ddcfad7aad93ae57c",
}
EXPECTED_MANIFEST = "d1ab7d0305369fa0bc356f4547e185302bca131b02464fd5e2082469ecbe51a7"
EXPECTED_CODE = "a8cd056ca236db779bab341bd36622d44f31fc721c6447c6ea0baeb9e5047ab5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/kitti-large-finetune-test")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    require_cuda()
    config = load_config("configs/kitti-large-finetune.toml")
    torch.set_num_threads(config.threads)
    if code_digest() != EXPECTED_CODE:
        raise ValueError("Model/evaluation source differs from the audited experiment")
    if not Path(config.manifest).is_file():
        raise FileNotFoundError(
            "Prepared larger-data manifest is missing; restore identical KITTI data first. "
            "This evaluation script never launches data recovery or training implicitly."
        )
    root = Path(
        snapshot_download(
            "kharma1/cv-lidar-camera-fusion",
            revision=REVISION,
            token=False,
            allow_patterns=[
                f"runs/kitti-large-finetune/{v}/{name}"
                for v in ("m0", "m1")
                for name in ("best.pt", "manifest.json")
            ],
        )
    )
    checkpoints = {
        variant: root / f"runs/kitti-large-finetune/{variant.lower()}/best.pt"
        for variant in EXPECTED_WEIGHTS
    }
    for variant, path in checkpoints.items():
        if sha256(path) != EXPECTED_WEIGHTS[variant]:
            raise ValueError(f"Unexpected final checkpoint: {variant}")
        if sha256(path.parent / "manifest.json") != EXPECTED_MANIFEST:
            raise ValueError("Unexpected recorded manifest")
    reconcile_manifest(config.manifest, checkpoints["M0"].parent / "manifest.json")
    manifest = load_manifest(config.manifest, verify_files=True)
    test_count = sum(frame["split"] == "test" for frame in manifest["frames"])
    if sha256(config.manifest) != EXPECTED_MANIFEST or test_count != 251:
        raise ValueError("Test data differs from the fixed protocol")
    output = Path(args.output)
    metric_file = output / "metrics.json"
    if not metric_file.exists():
        print("Evaluating B1/B2/M0/M1 on 251 test frames; no training", flush=True)
        compare(checkpoints["M0"], checkpoints["M1"], "test", output, config.manifest)
    result = json.loads(metric_file.read_text())
    if (
        result["split"] != "test"
        or result["manifest_sha256"] != EXPECTED_MANIFEST
        or result["checkpoints"] != EXPECTED_WEIGHTS
        or len(result["frames"]) != 251
    ):
        raise ValueError("Evaluation output does not match the final pair and test dataset")
    if args.publish:
        load_store("configs/huggingface.toml").publish_evaluation(output)
    print(
        json.dumps(
            {
                "split": result["split"],
                "frames": len(result["frames"]),
                "metrics": result["metrics"],
                "metrics_sha256": sha256(metric_file),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
