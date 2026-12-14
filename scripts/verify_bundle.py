"""Verify an extracted VPS bundle using only Python's standard library."""

import argparse
import hashlib
import json
from pathlib import Path


def verify(root):
    root = Path(root).resolve()
    report = json.loads((root / "bundle.json").read_text())
    if report.get("version") != 1:
        raise ValueError("Unsupported bundle version")
    for item in report["files"]:
        path = (root / item["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Bundle path escapes the extracted directory")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != item["sha256"]:
            raise ValueError(f"Checksum mismatch: {path}")
    return {
        "files_verified": len(report["files"]),
        "development": report["development"],
        "config": report["config"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    print(json.dumps(verify(args.root), indent=2))
