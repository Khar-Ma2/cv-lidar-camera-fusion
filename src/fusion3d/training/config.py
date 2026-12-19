"""Параметри навчання CNN на KITTI."""

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Config:
    """Параметри даних, оптимізації, ліміту часу та початкових ваг навчання."""

    manifest: str = "data/prepared-kitti-large/manifest.json"
    output: str = "checkpoints/kitti-large-finetune"
    seed: int = 0
    epochs: int = 10
    batch_size: int = 4
    crop: tuple[int, int] = (176, 608)
    learning_rate: float = 3e-5
    min_learning_rate: float = 3e-6
    workers: int = 2
    threads: int = 4
    max_hours: float = 4.0
    init_checkpoint: str = ""
    train_backbone: bool = True
    init_manifest: str = ""

    def __post_init__(self):
        """Перевірити діапазони параметрів та кратність розмірів crop числу 8."""
        if self.seed < 0 or min(self.epochs, self.batch_size, self.threads) < 1 or self.workers < 0:
            raise ValueError("Invalid seed, epochs, batch size, workers or threads")
        if len(self.crop) != 2 or any(size < 1 or size % 8 for size in self.crop):
            raise ValueError("Crop dimensions must be positive multiples of 8")
        if not 0 < self.min_learning_rate <= self.learning_rate or self.max_hours <= 0:
            raise ValueError("Invalid learning rate or time limit")
        if self.init_manifest and not self.init_checkpoint:
            raise ValueError("Initialization manifest requires an initialization checkpoint")

    def to_dict(self):
        """Повернути звичайний словник для JSON і checkpoint."""
        return asdict(self)

    def fingerprint(self):
        """Обчислити SHA-256 канонічного JSON параметрів для перевірки сумісності відновлення."""
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def load_config(path):
    """Прочитати TOML, перетворити crop на кортеж (H,W) та створити перевірений Config."""
    with open(path, "rb") as stream:
        values = tomllib.load(stream)
    if "crop" in values:
        values["crop"] = tuple(values["crop"])
    return Config(**values)
