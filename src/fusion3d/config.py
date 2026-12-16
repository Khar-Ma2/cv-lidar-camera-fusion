"""Strict run configuration loaded from TOML."""

import hashlib
import json
import math
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    manifest: str = "data/prepared/manifest.json"
    output: str = "checkpoints"
    seed: int = 0
    epochs: int = 30
    batch_size: int = 4
    crop: tuple[int, int] = (176, 608)
    learning_rate: float = 1e-3
    min_learning_rate: float = 1e-5
    workers: int = 2
    threads: int = 4
    sampler_mode: str = "scanline"
    sampler_rows: int = 96
    sampler_probability: float = 1.0
    max_hours: float = 4.0
    development: bool = False
    evidence: str = ""
    init_checkpoint: str = ""
    architecture: str = "early"
    train_backbone: bool = False
    init_manifest: str = ""

    def __post_init__(self):
        if self.architecture not in {
            "early",
            "multiscale",
            "residual",
            "guided_residual",
            "bilateral_residual",
            "multiradius_residual",
            "sparse_residual",
        }:
            raise ValueError("Unknown architecture")
        if self.architecture == "multiscale" and self.init_checkpoint:
            raise ValueError("Multiscale experiments must start from random initialization")
        if not isinstance(self.init_checkpoint, str):
            raise ValueError("init_checkpoint must be a path string")
        if type(self.train_backbone) is not bool or not isinstance(self.init_manifest, str):
            raise ValueError("Invalid backbone or transfer-manifest setting")
        if self.train_backbone and self.architecture != "sparse_residual":
            raise ValueError("Backbone fine-tuning is currently defined only for sparse refinement")
        if self.init_manifest and not self.init_checkpoint:
            raise ValueError("A transfer manifest requires an initialization checkpoint")
        integers = {
            "seed": self.seed,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "workers": self.workers,
            "threads": self.threads,
            "sampler_rows": self.sampler_rows,
        }
        if any(type(value) is not int for value in integers.values()) or self.seed < 0:
            raise ValueError("Seeds and counts must be integers; seed must be non-negative")
        if type(self.development) is not bool:
            raise ValueError("development must be a boolean")
        if not all(
            isinstance(value, (int, float)) and math.isfinite(value)
            for value in (
                self.learning_rate,
                self.min_learning_rate,
                self.max_hours,
                self.sampler_probability,
            )
        ):
            raise ValueError("Rates and time limits must be finite numbers")
        if self.sampler_mode not in {"scanline", "random"} or self.sampler_rows < 1:
            raise ValueError("Invalid sampler mode or row count")
        if not 0 < self.sampler_probability <= 1:
            raise ValueError("Sampler probability must be in (0,1]")
        if self.epochs < 1 or self.batch_size < 1 or self.workers < 0 or self.threads < 1:
            raise ValueError("Invalid epoch, batch, worker or thread count")
        if len(self.crop) != 2 or any(type(x) is not int or x <= 0 or x % 8 for x in self.crop):
            raise ValueError("Crop dimensions must be positive multiples of 8")
        if not 0 < self.min_learning_rate <= self.learning_rate or self.max_hours <= 0:
            raise ValueError("Invalid learning rate or time limit")

    def to_dict(self):
        values = asdict(self)
        if self.architecture == "early":
            values.pop("architecture")  # Preserve fingerprints of existing early-fusion runs.
        if not self.train_backbone:
            values.pop("train_backbone")
        if not self.init_manifest:
            values.pop("init_manifest")
        return values

    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()


def load_config(path):
    with Path(path).open("rb") as stream:
        values = tomllib.load(stream)
    if "crop" in values:
        values["crop"] = tuple(values["crop"])
    return Config(**values)
