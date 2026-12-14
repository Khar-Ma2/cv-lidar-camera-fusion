"""Portable source and prepared-data archive; excludes caches, raw downloads and credentials."""

import io
import json
import tarfile
from pathlib import Path

from fusion3d.config import load_config
from fusion3d.data.prepare import sha256
from fusion3d.training.runtime import preflight


def create_bundle(config_path, output, root=None):
    root = Path(root or Path(__file__).resolve().parents[2]).resolve()
    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    for field in ("manifest", "output", "evidence"):
        value = getattr(config, field)
        if value and Path(value).is_absolute():
            raise ValueError(f"Portable bundles require relative config paths: {field}")
    preflight(config, gpu=False)
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Bundle output already exists")
    selected = set()

    def include(path):
        path = Path(path)
        if path.is_symlink():
            raise ValueError(f"Bundle source must not be a symbolic link: {path}")
        path = path.resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Bundle source must be a file inside the project: {path}")
        selected.add(path)

    for name in (
        "README.md",
        "pyproject.toml",
        "uv.lock",
        "mise.toml",
        ".python-version",
    ):
        include(root / name)
    for directory in ("src", "configs", "scripts", "docs", "tests", "deploy"):
        for path in (root / directory).rglob("*"):
            if not path.is_file() or ".venv" in path.parts or "__pycache__" in path.parts:
                continue
            if path.suffix in {".py", ".toml", ".md", ".json", ".sh", ".lock"}:
                include(path)
    include(config_path)
    manifest_path = Path(config.manifest).resolve()
    include(manifest_path)
    for name in ("inspection.json", "readiness.json", "preflight.json"):
        sidecar = manifest_path.parent / name
        if sidecar.is_file():
            include(sidecar)
    manifest = json.loads(manifest_path.read_text())
    for frame in manifest["frames"]:
        include(manifest_path.parent / frame["file"])
        review = frame.get("calibration_review")
        if review:
            report_path = manifest_path.parent / review["report"]
            include(report_path)
            report = json.loads(report_path.read_text())
            for artifact in report["artifacts"]:
                include(report_path.parent / artifact["file"])
    if config.evidence:
        evidence_path = Path(config.evidence).resolve()
        include(evidence_path)
        evidence = json.loads(evidence_path.read_text())
        for artifact in evidence.get("artifacts", []):
            include(evidence_path.parent / artifact["file"])
    report = {
        "version": 1,
        "config": str(config_path.relative_to(root)),
        "manifest_sha256": sha256(manifest_path),
        "development": config.development,
        "files": [
            {
                "path": str(path.relative_to(root)),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in sorted(selected)
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    try:
        with tarfile.open(temporary, "w:gz") as archive:
            for path in sorted(selected):
                archive.add(path, arcname=str(path.relative_to(root)), recursive=False)
            content = (json.dumps(report, indent=2) + "\n").encode()
            info = tarfile.TarInfo("bundle.json")
            info.size, info.mode = len(content), 0o644
            archive.addfile(info, io.BytesIO(content))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "file": str(output),
        "sha256": sha256(output),
        "bytes": output.stat().st_size,
        "files": len(selected),
        "development": config.development,
    }
