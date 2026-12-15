"""Initialize a new experiment from a project checkpoint, without restoring optimizer state."""

import torch

from fusion3d.data.prepare import sha256


def initialize_from_checkpoint(model, path, manifest_sha256):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    identity = checkpoint["identity"]
    if identity["manifest_sha256"] != manifest_sha256:
        raise ValueError("Initialization checkpoint refers to another manifest")
    source_variant = identity["variant"]
    state = {name: value.clone() for name, value in checkpoint["model"].items()}
    mode = "same_variant"
    if source_variant == "m1" and model.variant == "m0":
        first = state["enc0.0.weight"]
        expanded = torch.zeros_like(model.state_dict()["enc0.0.weight"], device="cpu")
        if first.shape != expanded[:, 3:].shape:
            raise ValueError("Incompatible first convolution for M1 to M0 initialization")
        # M0 input order is RGB, sparse depth, validity; preserve the depth-only function.
        expanded[:, 3:] = first
        state["enc0.0.weight"] = expanded
        mode = "m1_to_m0_zero_rgb"
    elif source_variant != model.variant:
        raise ValueError("Only same-variant or M1 to M0 initialization is supported")
    model.load_state_dict(state, strict=True)
    return {
        "source_checkpoint_sha256": sha256(path),
        "source_variant": source_variant,
        "source_epoch": checkpoint["epoch"],
        "source_identity": identity,
        "mode": mode,
        "optimizer_state": "fresh",
        "scheduler_state": "fresh",
        "note": "New experiment using project weights; not training from random initialization",
    }
