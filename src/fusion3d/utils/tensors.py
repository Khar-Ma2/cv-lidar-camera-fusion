"""Перенесення тензорів batch зі збереженням решти метаданих."""

import torch


def move_batch(batch, device):
    """Перенести тензори словника batch на device, зберігши ID та інші метадані без змін."""
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }
