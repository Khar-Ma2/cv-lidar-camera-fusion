"""Завантаження готових ваг проєкту й сумісність попередніх назв параметрів."""

from dataclasses import fields

import torch

from fusion3d.model import DepthCompletion
from fusion3d.training.config import Config

OLD_NAMES = {
    "base.encoders.depth.": "backbone.encoder.",
    "base.fusions.": "backbone.projections.",
    "base.decoders.": "backbone.decoder.",
    "base.head.": "backbone.head.",
    "enc0.": "encoder0.",
    "enc1.": "encoder1.",
    "bridge.": "bottleneck.",
    "dec1.": "decoder1.",
    "dec0.": "decoder0.",
    "head.": "residual.",
    "affinity.": "local_logits.",
    "gate.": "local_gate.",
    "context_affinity.": "sparse_logits.",
    "context_gate.": "sparse_gate.",
    "context_color_strength": "sparse_color_strength",
}


def model_state(state):
    """Узгодити старі назви параметрів checkpoint із поточними іменами CNN.

    Повертає словник state_dict без зміни значень і форм тензорів.
    Для вже актуальних імен повертає вхідний словник.
    """
    if not any(name.startswith("base.") for name in state):
        return state
    renamed = {}
    for name, tensor in state.items():
        for old, new in OLD_NAMES.items():
            if name.startswith(old):
                name = new + name[len(old) :]
                break
        renamed[name] = tensor
    return renamed


def load_model(path, device):
    """Завантажити довірений checkpoint проєкту на device для прогнозування.

    Перевіряє тип архітектури та моделі, відновлює актуальні поля Config,
    перейменовує старі ключі ваг і завантажує state_dict у строгому режимі.
    Повертає (модель у eval, Config, identity з хешами експерименту).
    Файл завантажується через torch.load; джерело має бути довіреним.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    saved = checkpoint["config"]
    if saved.get("architecture", "sparse_residual") != "sparse_residual":
        raise ValueError("Only final sparse_residual checkpoints are supported")
    allowed = {field.name for field in fields(Config)}
    values = {key: value for key, value in saved.items() if key in allowed}
    values["crop"] = tuple(values["crop"])
    config = Config(**values)
    if checkpoint["identity"]["variant"] != "m0":
        raise ValueError("Expected the RGB+LiDAR checkpoint")
    model = DepthCompletion(train_backbone=config.train_backbone).to(device)
    model.load_state_dict(model_state(checkpoint["model"]), strict=True)
    return model.eval(), config, checkpoint["identity"]
