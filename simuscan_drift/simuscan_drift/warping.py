"""Warp AFM images with a per-row drift field."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .drift_field import DriftField


def warp_image(image: np.ndarray, field: DriftField) -> np.ndarray:
    image = np.asarray(image)
    if image.dtype != np.uint8:
        raise ValueError("warp_image expects an 8-bit uint8 image")
    if image.ndim not in (2, 3):
        raise ValueError("image must be 2-D grayscale or 3-D color")
    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError("color image must have 3 or 4 channels")
    height, width = image.shape[:2]
    if height != field.height:
        raise ValueError("field height does not match image height")

    grid_y, grid_x = np.mgrid[0:height, 0:width]
    x_in = grid_x.astype(np.float64) + field.dx_px[:, None]
    y_in = grid_y.astype(np.float64) + field.dy_px[:, None]
    coordinates = np.stack([y_in, x_in], axis=0)

    if image.ndim == 2:
        warped = ndimage.map_coordinates(
            image.astype(np.float32),
            coordinates,
            order=1,
            mode="nearest",
            prefilter=False,
        )
        return np.clip(np.rint(warped), 0, 255).astype(np.uint8)

    channels = []
    for channel in range(image.shape[2]):
        warped = ndimage.map_coordinates(
            image[..., channel].astype(np.float32),
            coordinates,
            order=1,
            mode="nearest",
            prefilter=False,
        )
        channels.append(np.clip(np.rint(warped), 0, 255).astype(np.uint8))
    return np.stack(channels, axis=2)
