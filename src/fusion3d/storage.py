"""Checkpoint storage, separate from the model, data source and training configuration."""

import os
import shutil
import tempfile
import tomllib
from pathlib import Path, PurePosixPath
from typing import Protocol

ARTIFACTS = {
    "best.pt",
    "last.pt",
    "config.json",
    "environment.json",
    "manifest.json",
    "metrics.csv",
    "learning_curves.png",
    "evidence.json",
    "initialization.json",
}

EVALUATION_ARTIFACTS = {
    "metrics.json",
    "metrics.md",
    "input_masks.npz",
    "error_by_distance.png",
    "summary.json",
    "summary.md",
    *(
        f"{method}_{index:02d}.png"
        for method in ("B1", "B2", "M0", "M1", "RGB")
        for index in range(3)
    ),
}

GEOMETRY_ARTIFACTS = {
    "reprojection.json",
    "comparison.json",
    "overlay.png",
    "views.png",
    "cloud.ply",
    "projected_depth.npy",
    "projection-conventions.json",
    "motion-diagnostics.json",
}

SCENE_ARTIFACTS = {
    "preview.json",
    "presentation.json",
    "comparison.png",
    "common_support.npz",
    "geometry_report.json",
    *(
        f"{variant}/{name}"
        for variant in ("m0", "m1", "target")
        for name in (
            "scene.json",
            "cloud.ply",
            "cloud_supported.ply",
            "views.png",
            "views_supported.png",
            "panel.png",
            "depth_pred.png",
            "depth_gt.png",
            "error.png",
            "overlay.png",
        )
    ),
    "m0/depth_pred.npy",
    "m1/depth_pred.npy",
}


class CheckpointStore(Protocol):
    def sync(self, run: Path) -> None:
        """Persist a completed local checkpoint and its run metadata."""
        ...


class HuggingFaceStore:
    def __init__(self, repo_id, prefix="runs", *, api=None):
        prefix_path = PurePosixPath(prefix)
        if not prefix or prefix_path.is_absolute() or ".." in prefix_path.parts:
            raise ValueError("Storage prefix must be a relative repository path")
        if api is None:
            from huggingface_hub import HfApi

            token = os.environ.get("HF_TOKEN")
            if not token:
                raise ValueError("Set HF_TOKEN through Colab Secrets or the process environment")
            api = HfApi(token=token)
        self.api, self.repo_id, self.prefix = api, repo_id, str(prefix_path)

    def sync(self, run: Path) -> None:
        run = Path(run)
        if not any((run / name).is_file() for name in ("best.pt", "last.pt")):
            raise ValueError("Run has no checkpoint to publish")
        remote = f"{self.prefix}/{run.parent.name}/{run.name}"
        self._upload(run, ARTIFACTS, remote)
        print(f"Checkpoint saved to HF: {self.repo_id}/{remote}", flush=True)

    def publish_evaluation(self, run: Path) -> None:
        run = Path(run)
        if not (run / "metrics.json").is_file():
            raise ValueError("Evaluation has no metrics.json")
        remote = f"evaluations/{run.name}"
        self._upload(run, EVALUATION_ARTIFACTS, remote)
        print(f"Evaluation saved to HF: {self.repo_id}/{remote}", flush=True)

    def restore(self, run: Path) -> None:
        run = Path(run)
        if run.exists():
            raise ValueError("Restore destination already exists")
        remote = f"{self.prefix}/{run.parent.name}/{run.name}"
        snapshot = (
            Path(
                self.api.snapshot_download(
                    repo_id=self.repo_id,
                    repo_type="model",
                    allow_patterns=[f"{remote}/{name}" for name in ARTIFACTS],
                )
            )
            / remote
        )
        if not (snapshot / "best.pt").is_file() or not (snapshot / "manifest.json").is_file():
            raise ValueError("Remote run needs best.pt and manifest.json")
        run.parent.mkdir(parents=True, exist_ok=True)
        run.mkdir()
        for name in ARTIFACTS:
            if (snapshot / name).is_file():
                shutil.copy2(snapshot / name, run / name)
        print(f"Restored HF run: {remote} -> {run}", flush=True)

    def publish_geometry(self, run: Path) -> None:
        run = Path(run)
        if not (run / "reprojection.json").is_file() or not (run / "comparison.json").is_file():
            raise ValueError("Geometry needs reprojection and comparison reports")
        remote = f"geometry/{run.name}"
        self._upload(run, GEOMETRY_ARTIFACTS, remote)
        print(f"Geometry saved to HF: {self.repo_id}/{remote}", flush=True)

    def publish_scenes(self, run: Path) -> None:
        run = Path(run)
        if not (run / "preview.json").is_file():
            raise ValueError("Scene preview needs preview.json")
        remote = f"previews/{run.name}"
        self._upload(run, SCENE_ARTIFACTS, remote)
        print(f"Scene preview saved to HF: {self.repo_id}/{remote}", flush=True)

    def publish_diagnostics(self, run: Path) -> None:
        run = Path(run)
        if not (run / "diagnostics.json").is_file():
            raise ValueError("Diagnostics report is missing")
        remote = f"diagnostics/{run.name}"
        self._upload(run, {"diagnostics.json", "diagnostics.md"}, remote)
        print(f"Diagnostics saved to HF: {self.repo_id}/{remote}", flush=True)

    def publish_experiment(self, run: Path) -> None:
        run = Path(run)
        if not (run / "plan.json").is_file():
            raise ValueError("Experiment plan is missing")
        remote = f"experiments/{run.name}"
        self._upload(run, {"plan.json", "result.json", "summary.md"}, remote)
        print(f"Experiment saved to HF: {self.repo_id}/{remote}", flush=True)

    def _upload(self, run, artifacts, remote):
        # Upload a fixed snapshot; temporary files and unrelated data cannot enter the commit.
        with tempfile.TemporaryDirectory(prefix="fusion3d-publish-") as temporary:
            for name in sorted(artifacts):
                path = run / name
                if (
                    path.is_file()
                    and not path.is_symlink()
                    and path.resolve().is_relative_to(run.resolve())
                ):
                    destination = Path(temporary) / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, destination)
            self.api.upload_folder(
                repo_id=self.repo_id,
                repo_type="model",
                folder_path=temporary,
                path_in_repo=remote,
                allow_patterns=sorted(artifacts),
                commit_message=f"Save {remote}",
            )

    def publish_card(self, path):
        self.api.upload_file(
            repo_id=self.repo_id,
            repo_type="model",
            path_or_fileobj=str(path),
            path_in_repo="README.md",
            commit_message="Document depth completion model",
        )


def load_store(path):
    with Path(path).open("rb") as stream:
        values = tomllib.load(stream)
    if values.get("backend") != "huggingface":
        raise ValueError("Checkpoint backend must be huggingface")
    return HuggingFaceStore(values["repo_id"], values.get("prefix", "runs"))
