"""Plain measures of how much a batch of 32x32 pictures looks like the training monsters.

Each one is a number a person can check by eye on the pictures; none needs another trained network.
"""
from __future__ import annotations

import numpy as np

from .sprites import BACKGROUND

CLOSE = 24  # two colours count as the same when every channel is within this many steps of 255


def symmetry(images: np.ndarray) -> float:
    """Share of pixels that match their mirror image across the middle column. Training monsters: 1.0."""
    diff = np.abs(images.astype(int) - images[:, :, ::-1].astype(int)).max(axis=3)
    return float((diff <= CLOSE).mean())


def clean_background(images: np.ndarray) -> float:
    """Share of the pixels in the 2-pixel frame around the edge that are the background colour."""
    frame = np.ones((32, 32), dtype=bool)
    frame[2:-2, 2:-2] = False
    diff = np.abs(images[:, frame].astype(int) - BACKGROUND.astype(int)).max(axis=2)
    return float((diff <= CLOSE).mean())


def colours(images: np.ndarray) -> float:
    """Median number of different colours in one picture, after rounding each channel to steps of 32.
    Pixel art uses few colours; noise uses hundreds."""
    q = images.astype(int) // 32
    keys = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
    return float(np.median([len(np.unique(k)) for k in keys]))


def nearest_distance(images: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """For every picture, the mean absolute difference per channel (0 to 255) to the closest reference picture."""
    a = images.reshape(len(images), -1).astype(np.float32)
    b = reference.reshape(len(reference), -1).astype(np.float32)
    out = np.empty(len(a), dtype=np.float32)
    for i in range(0, len(a), 64):
        out[i : i + 64] = np.abs(a[i : i + 64, None, :] - b[None]).mean(axis=2).min(axis=1)
    return out


def report(images: np.ndarray, training: np.ndarray) -> dict:
    nd = nearest_distance(images, training)
    return {
        "pictures": int(len(images)),
        "symmetry": round(symmetry(images), 3),
        "clean_background": round(clean_background(images), 3),
        "median_colours": colours(images),
        "nearest_training_distance_median": round(float(np.median(nd)), 1),
        "near_copies": int((nd < 3).sum()),
    }
