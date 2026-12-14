"""Reproducible subsets of valid depth pixels."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SparseSampler:
    mode: str = "scanline"
    rows: int = 96
    probability: float = 1.0

    def __post_init__(self):
        if self.mode not in {"scanline", "random"}:
            raise ValueError("Unknown sampling mode")
        if self.rows < 1 or not 0 < self.probability <= 1:
            raise ValueError("rows must be positive; probability must be in (0,1]")

    def __call__(self, valid, rng):
        valid = np.asarray(valid, dtype=bool)
        result = np.zeros_like(valid)
        occupied = np.flatnonzero(valid.any(axis=1))
        if not len(occupied):
            return result
        if len(occupied) <= self.rows:
            selected = occupied
        else:
            selected = np.unique(
                np.rint(np.linspace(occupied[0], occupied[-1], self.rows)).astype(int)
            )
        if self.mode == "scanline":
            result[selected] = valid[selected]
            result &= rng.random(valid.shape) < self.probability
        else:
            fraction = valid[selected].sum() / valid.sum() * self.probability
            result = valid & (rng.random(valid.shape) < fraction)
        return result
