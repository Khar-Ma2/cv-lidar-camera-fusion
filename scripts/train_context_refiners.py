"""Two predeclared paired context experiments from one audited depth-only control."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from train_refiners import iteration

from fusion3d.config import load_config
from fusion3d.data.prepare import sha256, write_json
from fusion3d.models.multiscale import build_model
from fusion3d.storage import load_store
from fusion3d.training.engine import evaluate, make_dataset
from fusion3d.training.evaluation import load_model
from fusion3d.training.initialization import initialize_from_checkpoint
from fusion3d.training.runtime import code_digest, require_cuda, seed_everything


def publish_audit(campaign, store):
    """Include forward checks in the storage interface's permitted summary artifact."""
    sections = ["# Context experiment initialization checks", ""]
    for filename in ("reference-evaluation.json", "initialization-audit.json"):
        value = json.loads((campaign / filename).read_text())
        sections += [f"## {filename}", "", "```json", json.dumps(value, indent=2), "```", ""]
    (campaign / "summary.md").write_text("\n".join(sections))
    store.publish_experiment(campaign)


@torch.inference_mode()
def audit_initialization(configs, reference, device):
    sample = make_dataset(configs[0], "dev")[0]
    image, sparse, mask = (
        sample[key].unsqueeze(0).to(device) for key in ("image", "sparse", "mask_in")
    )
    audits = []
    for config in configs:
        for variant in ("m1", "m0"):
            seed_everything(config.seed, config.threads)
            model = build_model(variant, config.architecture).to(device).eval()
            initialize_from_checkpoint(model, config.init_checkpoint, sha256(config.manifest))
            for height, width in (config.crop, image.shape[-2:]):
                inputs = tuple(value[..., :height, :width] for value in (image, sparse, mask))
                expected = reference(*inputs)
                observed = model(*inputs)
                torch.testing.assert_close(observed, expected, rtol=0, atol=0)
                audits.append(
                    {
                        "architecture": config.architecture,
                        "variant": variant,
                        "shape": [height, width],
                        "max_difference": 0.0,
                    }
                )
            del model
    return {"frame_id": sample["id"], "forward_only": True, "checks": audits}


def main():
    device = require_cuda()
    configs = [
        load_config(f"configs/kitti-{name}-residual.toml") for name in ("multiradius", "sparse")
    ]
    store = load_store("configs/huggingface.toml")
    source = Path(configs[0].init_checkpoint)
    if not source.exists():
        store.restore(source.parent)
    if sha256(source) != "3ed97a66afbf451716af535bdbfef9f206e8fd8b5b0f11a87a22235adb5b3ea1":
        raise ValueError("Expected the audited bilateral depth-only control")
    seed_everything(configs[0].seed, configs[0].threads)
    reference, _, identity = load_model(source, device)
    if identity["manifest_sha256"] != sha256(configs[0].manifest):
        raise ValueError("Reference data differs")
    baseline = evaluate(
        reference, DataLoader(make_dataset(configs[0], "dev"), batch_size=1), device
    )
    baseline_mae = baseline["held"]["mae_m"]
    np.testing.assert_allclose(baseline_mae, 0.3967758528138317, rtol=1e-6)
    campaign = Path("outputs/kitti-context-campaign")
    campaign.mkdir(parents=True, exist_ok=True)
    plan = {
        "experiments": [config.to_dict() for config in configs],
        "max_architecture_iterations": 2,
        "code_sha256": code_digest(),
        "source_checkpoint_sha256": sha256(source),
        "baseline_dev_mae_m": baseline_mae,
        "previous_rgb_dev_mae_m": 0.3965870496813458,
        "previous_rgb_checkpoint_sha256": (
            "134a959b4915c0ff8f23e7f039cb4b7170a686822d5adf1d4cbfa1402f00ae68"
        ),
        "selection": "Lowest complete dev held MAE, including previous checkpoints",
        "execution": "Both experiments run; each starts from the same bilateral M1",
        "hypotheses": {
            "multiradius_residual": (
                "A zero-gated 3x3 dilation-2 RGB-weighted prediction stencil adds context"
            ),
            "sparse_residual": (
                "A zero-gated masked 5x5 RGB-weighted raw-LiDAR stencil adds local evidence; "
                "empty windows are skipped and corrections are bounded to 2 m"
            ),
        },
        "limits": "One seed, one dev drive; exploratory selection, no significance claim",
        "test_used": False,
    }
    plan_path = campaign / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("Campaign changed; use another directory")
    write_json(plan_path, plan)
    write_json(campaign / "reference-evaluation.json", baseline)
    write_json(
        campaign / "initialization-audit.json", audit_initialization(configs, reference, device)
    )
    publish_audit(campaign, store)
    results = [iteration(config, store, baseline_mae) for config in configs]
    candidates = {"previous/M0": plan["previous_rgb_dev_mae_m"], "previous/M1": baseline_mae}
    for config, result in zip(configs, results, strict=True):
        for variant in ("M0", "M1"):
            candidates[f"{config.architecture}/{variant}"] = result["scores_mae_m"][variant]
    write_json(
        campaign / "result.json",
        {
            "completed": True,
            "test_used": False,
            "iterations": results,
            "scores_mae_m": candidates,
            "lowest_dev_mae": min(candidates, key=candidates.get),
            "limits": plan["limits"],
        },
    )
    store.publish_experiment(campaign)
    print("Two context experiments completed; no further automatic training", flush=True)


if __name__ == "__main__":
    main()
