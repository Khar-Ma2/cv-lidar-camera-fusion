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
        # Upload a fixed snapshot; temporary files and unrelated data cannot enter the commit.
        with tempfile.TemporaryDirectory(prefix="fusion3d-publish-") as temporary:
            for name in sorted(ARTIFACTS):
                path = run / name
                if path.is_file() and not path.is_symlink():
                    shutil.copy2(path, Path(temporary) / name)
            self.api.upload_folder(
                repo_id=self.repo_id,
                repo_type="model",
                folder_path=temporary,
                path_in_repo=remote,
                allow_patterns=sorted(ARTIFACTS),
                commit_message=f"Save {run.parent.name}/{run.name} checkpoint",
            )
        print(f"Checkpoint saved to HF: {self.repo_id}/{remote}", flush=True)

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
