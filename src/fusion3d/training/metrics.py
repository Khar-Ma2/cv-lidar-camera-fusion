"""Pixel-weighted metrics accumulated in metres."""

from dataclasses import dataclass

import torch


def masked_l1(prediction, target, mask):
    if not mask.any():
        raise ValueError("Loss mask is empty")
    values = prediction[mask]
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite prediction")
    return (values - target[mask]).abs().mean()


@dataclass
class DepthMetrics:
    absolute: float = 0.0
    squared: float = 0.0
    count: int = 0
    empty_frames: int = 0

    def update(self, prediction, target, mask):
        self.empty_frames += int((~mask.flatten(1).any(dim=1)).sum().item())
        errors = (prediction[mask].double() - target[mask].double()) * 80
        if not torch.isfinite(errors).all():
            raise ValueError("Non-finite prediction or target on evaluation pixels")
        self.absolute += errors.abs().sum().item()
        self.squared += errors.square().sum().item()
        self.count += errors.numel()

    def result(self):
        if not self.count:
            raise ValueError("No evaluation pixels")
        return {
            "mae_m": self.absolute / self.count,
            "rmse_m": (self.squared / self.count) ** 0.5,
            "mae_mm": self.absolute / self.count * 1000,
            "rmse_mm": (self.squared / self.count) ** 0.5 * 1000,
            "pixels": self.count,
            "empty_frames": self.empty_frames,
        }


class DistanceMetrics:
    def __init__(self):
        self.bins = [DepthMetrics() for _ in range(8)]

    def update(self, prediction, target, mask):
        metres = target * 80
        for index, accumulator in enumerate(self.bins):
            lower, upper = index * 10, (index + 1) * 10
            upper_mask = metres <= upper if index == 7 else metres < upper
            accumulator.update(prediction, target, mask & (metres >= lower) & upper_mask)

    def result(self):
        return [
            {
                "lower_m": index * 10,
                "upper_m": (index + 1) * 10,
                **(item.result() if item.count else {"mae_m": None, "rmse_m": None, "pixels": 0}),
            }
            for index, item in enumerate(self.bins)
        ]
