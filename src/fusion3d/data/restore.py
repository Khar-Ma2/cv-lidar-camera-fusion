"""Recover recorded metadata only after regenerated frames match the training dataset."""

import json
from pathlib import Path

from fusion3d.data.dataset import load_manifest
from fusion3d.data.prepare import sha256, write_json


def reconcile_manifest(prepared, recorded):
    prepared, recorded = Path(prepared), Path(recorded)
    current = load_manifest(prepared, verify_files=True)
    original = json.loads(recorded.read_text())
    if sha256(prepared) == sha256(recorded):
        return
    for key in ("version", "kind", "depth_scale", "provenance", "frames"):
        if current.get(key) != original.get(key):
            raise ValueError(f"Regenerated dataset differs from the checkpoint: {key}")
    # index_sha256 includes absolute source paths, which change in a fresh Colab session.
    backup = prepared.with_suffix(".regenerated.json")
    if backup.exists():
        raise ValueError("Regenerated manifest backup already exists")
    backup.write_bytes(prepared.read_bytes())
    prepared.write_bytes(recorded.read_bytes())
    write_json(
        prepared.with_suffix(".restoration.json"),
        {
            "regenerated_sha256": sha256(backup),
            "recorded_sha256": sha256(recorded),
            "verified_frames": len(current["frames"]),
            "reason": "Same frames, splits, calibration and provenance; restored recorded metadata",
        },
    )
