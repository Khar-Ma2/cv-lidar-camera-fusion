"""Reuse an archived manifest only when every frame and all portable metadata match."""

import argparse
import json
from pathlib import Path

from fusion3d.data.prepare import sha256, write_json


def reuse(reference, prepared, audit):
    reference, prepared, audit = Path(reference), Path(prepared), Path(audit)
    current_path = prepared / "manifest.json"
    reference_bytes = reference.read_bytes()
    canonical = json.loads(reference_bytes)
    rebuilt = json.loads(current_path.read_text())
    # The import index hashes absolute source paths; frame content and geometry must match.
    if {k: v for k, v in canonical.items() if k != "index_sha256"} != {
        k: v for k, v in rebuilt.items() if k != "index_sha256"
    }:
        raise ValueError("Frame records or portable metadata differ from the archived manifest")
    for frame in canonical["frames"]:
        path = prepared / frame["file"]
        if not path.resolve().is_relative_to(prepared.resolve()) or sha256(path) != frame["sha256"]:
            raise ValueError(f"Frame file differs: {frame['id']}")
    if reference_bytes == current_path.read_bytes() and audit.exists():
        saved = json.loads(audit.read_text())
        if saved["canonical_manifest_sha256"] != sha256(reference):
            raise ValueError("Existing audit refers to a different canonical manifest")
        return saved
    report = {
        "canonical_manifest_sha256": sha256(reference),
        "rebuilt_manifest_sha256": sha256(current_path),
        "frames": len(canonical["frames"]),
        "all_frame_records_identical": True,
        "all_frame_file_hashes_verified": True,
        "differing_metadata_keys": [k for k in canonical if canonical[k] != rebuilt.get(k)],
        "note": "Reusing an archived manifest; import index hashes environment-specific paths",
    }
    if reference_bytes != current_path.read_bytes():
        backup = audit.with_name("rebuilt-manifest.json")
        if backup.exists() and backup.read_bytes() != current_path.read_bytes():
            raise ValueError("A different rebuilt manifest was already archived")
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_bytes(current_path.read_bytes())
    write_json(audit, report)
    current_path.write_bytes(reference_bytes)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--prepared", default="data/prepared-kitti")
    parser.add_argument("--audit", default="outputs/kitti-multiscale/dataset-equivalence.json")
    args = parser.parse_args()
    print(json.dumps(reuse(args.reference, args.prepared, args.audit), indent=2))
