"""Піксельне накопичення похибок і метрики глибини в метрах."""

from dataclasses import dataclass

import torch


def masked_l1(prediction, target, mask):
    """Обчислити середню абсолютну похибку лише в пікселях булевої mask.

    prediction і target мають однакову форму й нормування глибини /80.
    Повертає скалярний тензор для навчання в цьому нормуванні.
    Порожня маска або нечисловий прогноз спричиняють ValueError.
    """
    if not mask.any():
        raise ValueError("Loss mask is empty")
    values = prediction[mask]
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite prediction")
    return (values - target[mask]).abs().mean()


@dataclass
class DepthMetrics:
    """Накопичувач абсолютних і квадратних похибок за всіма оцінюваними пікселями."""

    absolute: float = 0.0
    squared: float = 0.0
    count: int = 0
    empty_frames: int = 0

    def update(self, prediction, target, mask):
        """Додати похибки batch до сум без усереднення окремих кадрів.

        prediction і target нормовані діленням на 80; mask – булева маска.
        Перед накопиченням різниця переводиться в метри та float64.
        Окремо рахує кадри без оцінюваних пікселів.
        """
        self.empty_frames += int((~mask.flatten(1).any(dim=1)).sum().item())
        errors = (prediction[mask].double() - target[mask].double()) * 80
        if not torch.isfinite(errors).all():
            raise ValueError("Non-finite prediction or target on evaluation pixels")
        self.absolute += errors.abs().sum().item()
        self.squared += errors.square().sum().item()
        self.count += errors.numel()

    def result(self):
        """Повернути MAE/RMSE у метрах і міліметрах, число пікселів та порожніх кадрів."""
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
    """Ті самі піксельні метрики в інтервалах еталонної глибини по 10 метрів."""

    def __init__(self):
        """Створити вісім накопичувачів для діапазону від 0 до 80 м."""
        self.bins = [DepthMetrics() for _ in range(8)]

    def update(self, prediction, target, mask):
        """Розподілити оцінювані пікселі за target; останній інтервал включає 80 м."""
        metres = target * 80
        for index, accumulator in enumerate(self.bins):
            lower, upper = index * 10, (index + 1) * 10
            upper_mask = metres <= upper if index == 7 else metres < upper
            accumulator.update(prediction, target, mask & (metres >= lower) & upper_mask)

    def result(self):
        """Повернути список інтервалів з метриками; для порожнього інтервалу похибки дорівнюють
        None.
        """
        return [
            {
                "lower_m": index * 10,
                "upper_m": (index + 1) * 10,
                **(item.result() if item.count else {"mae_m": None, "rmse_m": None, "pixels": 0}),
            }
            for index, item in enumerate(self.bins)
        ]
