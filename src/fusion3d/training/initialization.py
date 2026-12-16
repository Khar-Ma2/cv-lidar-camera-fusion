"""Initialize a new experiment from a project checkpoint, without restoring optimizer state."""

import torch

from fusion3d.data.prepare import sha256


def initialize_from_checkpoint(model, path, manifest_sha256):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    identity = checkpoint["identity"]
    if identity["manifest_sha256"] != manifest_sha256:
        raise ValueError("Initialization checkpoint refers to another manifest")
    if getattr(model, "context", None):
        if (
            identity["variant"] != "m1"
            or checkpoint["config"].get("architecture") != "bilateral_residual"
        ):
            raise ValueError("Context refinement requires the bilateral depth-only control")
        state = {name: value.clone() for name, value in checkpoint["model"].items()}
        state["enc0.0.weight"][:, :3] = 0
        state["color_strength"] = torch.zeros_like(state["color_strength"])
        # Retain identically seeded new heads; their zero gate preserves the source function.
        initial = model.state_dict()
        state.update({k: v for k, v in initial.items() if k.startswith("context_")})
        model.load_state_dict(state, strict=True)
        return {
            "source_checkpoint_sha256": sha256(path),
            "source_variant": "m1",
            "source_epoch": checkpoint["epoch"],
            "source_identity": identity,
            "mode": "bilateral_control_with_zero_rgb_kernels_and_context_gate",
            "optimizer_state": "fresh",
            "scheduler_state": "fresh",
            "note": "Identical source and new heads for both variants; frozen original backbone",
        }
    if getattr(model, "bilateral", False):
        if (
            identity["variant"] != "m1"
            or checkpoint["config"].get("architecture") != "guided_residual"
        ):
            raise ValueError("RGB distance refinement requires the audited guided depth control")
        state = {name: value.clone() for name, value in checkpoint["model"].items()}
        # The source control always used zero RGB. Zero those unused kernels so the
        # fusion variant initially has the same function even with actual RGB.
        state["enc0.0.weight"][:, :3] = 0
        state["color_strength"] = torch.zeros_like(model.color_strength, device="cpu")
        model.load_state_dict(state, strict=True)
        return {
            "source_checkpoint_sha256": sha256(path),
            "source_variant": "m1",
            "source_epoch": checkpoint["epoch"],
            "source_identity": identity,
            "mode": "guided_control_with_zero_rgb_kernels_and_color_bias",
            "optimizer_state": "fresh",
            "scheduler_state": "fresh",
            "note": "Same warm start for both controls; frozen original backbone",
        }
    if hasattr(model, "base"):
        if identity["variant"] != "m1" or checkpoint["config"].get("architecture") != "multiscale":
            raise ValueError("Refiner requires a project multiscale M1 checkpoint")
        model.base.load_state_dict(checkpoint["model"], strict=True)
        return {
            "source_checkpoint_sha256": sha256(path),
            "source_variant": "m1",
            "source_epoch": checkpoint["epoch"],
            "source_identity": identity,
            "mode": "frozen_m1_with_zero_output_refiner",
            "optimizer_state": "fresh",
            "scheduler_state": "fresh",
            "note": "Only the randomly initialized corrector is trained; M1 is frozen",
        }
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
