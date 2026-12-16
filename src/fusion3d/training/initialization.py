"""Initialize a new experiment from a project checkpoint, without restoring optimizer state."""

import torch

from fusion3d.data.dataset import load_manifest
from fusion3d.data.prepare import sha256


def initialize_from_checkpoint(
    model, path, manifest_sha256, *, transfer_manifest="", target_manifest=None
):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    identity = checkpoint["identity"]
    if transfer_manifest:
        if sha256(transfer_manifest) != identity["manifest_sha256"]:
            raise ValueError("Transfer manifest does not match the initialization checkpoint")
        if not target_manifest or sha256(target_manifest) != manifest_sha256:
            raise ValueError("Target transfer manifest differs")
        original = load_manifest(transfer_manifest, verify_files=True)
        target = load_manifest(target_manifest, verify_files=True)

        def held_frames(manifest):
            return {frame["id"]: frame for frame in manifest["frames"] if frame["split"] != "fit"}

        if held_frames(original) != held_frames(target):
            raise ValueError("Transfer must preserve every dev/test record and frame hash")
        if (
            identity["variant"] != "m1"
            or checkpoint["config"].get("architecture") != "sparse_residual"
            or getattr(model, "context", None) != "sparse"
        ):
            raise ValueError("Larger-data transfer requires the project sparse M1 control")
        state = {name: value.clone() for name, value in checkpoint["model"].items()}
        state["enc0.0.weight"][:, :3] = 0
        state["color_strength"].zero_()
        state["context_color_strength"].zero_()
        model.load_state_dict(state, strict=True)
        return {
            "source_checkpoint_sha256": sha256(path),
            "source_variant": "m1",
            "source_epoch": checkpoint["epoch"],
            "source_identity": identity,
            "mode": "same_sparse_control_on_enlarged_fit_with_unchanged_dev_test",
            "source_manifest_sha256": sha256(transfer_manifest),
            "target_manifest_sha256": manifest_sha256,
            "optimizer_state": "fresh",
            "scheduler_state": "fresh",
            "train_backbone": model.train_backbone,
            "note": "Both variants start from the identical function; only fit data expands",
        }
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
