"""Початкові ваги для донавчання зі збереженням dev/test-розбиття."""

import torch

from fusion3d.data.dataset import load_manifest
from fusion3d.training.checkpoint import model_state
from fusion3d.utils.files import sha256


def initialize_from_checkpoint(
    model, path, manifest_sha256, *, transfer_manifest="", target_manifest=None
):
    """Завантажити початкові ваги RGB+LiDAR без стану оптимізатора.

    path задає checkpoint, manifest_sha256 – поточний набір. Якщо набір
    розширено, transfer_manifest і target_manifest мають підтвердити
    незмінність усіх dev/test-записів. Завантажує лише ваги та повертає
    метадані їх походження; оновлення параметрів не виконується.
    """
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
            """Вибрати dev/test-записи manifest за ID для точного зіставлення розбиття."""
            return {
                row["id"]: row for row in load_manifest(path)["frames"] if row["split"] != "fit"
            }

        if held(transfer_manifest) != held(target_manifest):
            raise ValueError("Warm start must preserve every dev/test record")
    elif identity["manifest_sha256"] != manifest_sha256:
        raise ValueError("Initialization checkpoint refers to another manifest")
    if identity["variant"] != "m0":
        raise ValueError("Initialization requires an RGB+LiDAR checkpoint")
    state = model_state(saved["model"])
    model.load_state_dict(state, strict=True)
    return {
        "source_checkpoint_sha256": sha256(path),
        "source_manifest_sha256": identity["manifest_sha256"],
        "target_manifest_sha256": manifest_sha256,
        "source_epoch": saved["epoch"],
    }
