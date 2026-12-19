"""Optional Hugging Face backup of training checkpoints."""

import os
import tomllib
from pathlib import Path
from typing import Protocol


class CheckpointStore(Protocol):
    def sync(self, run: Path) -> None: ...


class HuggingFaceStore:
    def __init__(self, repo_id, prefix="runs"):
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN")
        if not token:
            raise ValueError("Set HF_TOKEN in Colab Secrets or the process environment")
        self.api = HfApi(token=token)
        self.repo_id, self.prefix = repo_id, prefix

    def sync(self, run):
        run = Path(run)
        self.api.upload_folder(
            repo_id=self.repo_id,
            repo_type="model",
            folder_path=str(run),
            path_in_repo=f"{self.prefix}/{run.parent.name}/{run.name}",
            allow_patterns=[
                "best.pt",
                "last.pt",
                "config.json",
                "manifest.json",
                "metrics.csv",
                "environment.json",
                "initialization.json",
                "learning_curves.png",
            ],
            commit_message=f"Save {run.parent.name}/{run.name}",
        )


def load_store(path):
    with Path(path).open("rb") as stream:
        settings = tomllib.load(stream)
    return HuggingFaceStore(settings["repo_id"], settings.get("prefix", "runs"))
