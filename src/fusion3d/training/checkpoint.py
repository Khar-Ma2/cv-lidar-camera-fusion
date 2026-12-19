"""Load final project checkpoints, including weights saved before the code cleanup."""

from dataclasses import fields

import torch

from fusion3d.model import DepthCompletion
from fusion3d.training.config import Config

OLD_NAMES = {
    "base.encoders.depth.": "backbone.encoder.",
    "base.fusions.": "backbone.projections.",
    "base.decoders.": "backbone.decoder.",
    "base.head.": "backbone.head.",
    "enc0.": "encoder0.",
    "enc1.": "encoder1.",
    "bridge.": "bottleneck.",
    "dec1.": "decoder1.",
    "dec0.": "decoder0.",
    "head.": "residual.",
    "affinity.": "local_logits.",
    "gate.": "local_gate.",
    "context_affinity.": "sparse_logits.",
    "context_gate.": "sparse_gate.",
    "context_color_strength": "sparse_color_strength",
}


def model_state(state):
    """Translate names only; tensor values and dimensions remain unchanged."""
    if not any(name.startswith("base.") for name in state):
        return state
    renamed = {}
    for name, tensor in state.items():
        for old, new in OLD_NAMES.items():
            if name.startswith(old):
                name = new + name[len(old) :]
                break
        renamed[name] = tensor
    return renamed


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    saved = checkpoint["config"]
    if saved.get("architecture", "sparse_residual") != "sparse_residual":
        raise ValueError("Only final sparse_residual checkpoints are supported")
    allowed = {field.name for field in fields(Config)}
    values = {key: value for key, value in saved.items() if key in allowed}
    values["crop"] = tuple(values["crop"])
    config = Config(**values)
    variant = checkpoint["identity"]["variant"]
    if variant not in {"m0", "m1"}:
        raise ValueError("Expected an M0 or M1 checkpoint")
    model = DepthCompletion(use_rgb=variant == "m0", train_backbone=config.train_backbone).to(
        device
    )
    model.load_state_dict(model_state(checkpoint["model"]), strict=True)
    return model.eval(), config, checkpoint["identity"]
