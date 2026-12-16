"""One additional paired RGB-distance experiment from the best guided depth control."""

from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader
from train_refiners import iteration

from fusion3d.config import load_config
from fusion3d.data.prepare import sha256, write_json
from fusion3d.storage import load_store
from fusion3d.training.engine import evaluate, make_dataset
from fusion3d.training.evaluation import load_model
from fusion3d.training.runtime import require_cuda, seed_everything


def main():
    device = require_cuda()
    config = load_config("configs/kitti-bilateral-residual.toml")
    store = load_store("configs/huggingface.toml")
    source = Path(config.init_checkpoint)
    if not source.parent.exists():
        store.restore(source.parent)
    if sha256(source) != "7fd56582eed9462f3d2b92d9944f8f4a7c259a13442dbddf4de4415c51a0c9c8":
        raise ValueError("Expected the completed guided depth-only control")
    seed_everything(config.seed, config.threads)
    reference, _, identity = load_model(source, device)
    if identity["manifest_sha256"] != sha256(config.manifest):
        raise ValueError("Reference data differs")
    metrics = evaluate(reference, DataLoader(make_dataset(config, "dev"), batch_size=1), device)
    baseline = metrics["held"]["mae_m"]
    np.testing.assert_allclose(baseline, 0.39864080905595634, rtol=1e-6)
    output = Path("outputs") / Path(config.output).name
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "reference-evaluation.json", metrics)
    iteration(config, store, baseline)
    print("Additional RGB-distance experiment completed; no automatic further runs", flush=True)


if __name__ == "__main__":
    main()
