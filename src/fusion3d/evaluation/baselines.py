"""Interpolation baselines with explicit handling of degenerate samples."""

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import distance_transform_edt
from scipy.spatial import QhullError


def interpolate(sparse, linear=False):
    valid = sparse > 0
    if not valid.any():
        raise ValueError("Interpolation requires at least one sparse measurement")
    nearest_indices = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    nearest = sparse[tuple(nearest_indices)]
    if not linear:
        return nearest, False
    points = np.column_stack(np.nonzero(valid))
    if len(points) < 3:
        return nearest, True
    try:
        query = np.moveaxis(np.indices(sparse.shape), 0, -1)
        output = LinearNDInterpolator(points, sparse[valid])(query)
    except QhullError:
        return nearest, True
    return np.where(np.isfinite(output), output, nearest).astype(np.float32), False
