"""Warm start the final model while preserving the dev/test split."""

import torch

from fusion3d.data.dataset import load_manifest
from fusion3d.training.checkpoint import model_state
from fusion3d.utils.files import sha256


def initialize_from_checkpoint(
    model, path, manifest_sha256, *, transfer_manifest="", target_manifest=None
):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    identity = saved["identity"]
    if saved["config"].get("architecture", "sparse_residual") != "sparse_residual":
        raise ValueError("Initialization requires the final project architecture")
    if transfer_manifest:
        if sha256(transfer_manifest) != identity["manifest_sha256"]:
            raise ValueError("Initialization manifest differs from its checkpoint")
        if not target_manifest or sha256(target_manifest) != manifest_sha256:
            raise ValueError("Target manifest differs")

        def held(path):
            return {
                row["id"]: row for row in load_manifest(path)["frames"] if row["split"] != "fit"
            }

        if held(transfer_manifest) != held(target_manifest):
            raise ValueError("Warm start must preserve every dev/test record")
        if identity["variant"] != "m1":
            raise ValueError("Enlarged-data warm start requires the project LiDAR control")
    elif identity["manifest_sha256"] != manifest_sha256:
        raise ValueError("Initialization checkpoint refers to another manifest")
    state = {name: tensor.clone() for name, tensor in model_state(saved["model"]).items()}
    if identity["variant"] == "m1":
        state["encoder0.0.weight"][:, :3] = 0
        state["color_strength"].zero_()
        state["sparse_color_strength"].zero_()
    elif identity["variant"] != model.variant:
        raise ValueError("Incompatible initialization variant")
    model.load_state_dict(state, strict=True)
    return {
        "source_checkpoint_sha256": sha256(path),
        "source_manifest_sha256": identity["manifest_sha256"],
        "target_manifest_sha256": manifest_sha256,
        "source_epoch": saved["epoch"],
        "source_variant": identity["variant"],
    }
