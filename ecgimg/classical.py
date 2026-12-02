"""Approach A (baseline): decide trace pixels with fixed colour rules, no learning."""
from __future__ import annotations

import cv2
import numpy as np


def trace_prob(image: np.ndarray) -> np.ndarray:
    """1.0 where a pixel is dark and not red/pink (the grid), else 0.0."""
    img = image.astype(np.int16)
    b, g, r = img[..., 0], img[..., 1], img[..., 2]
    value = img.max(axis=2).astype(np.uint8)
    otsu, _ = cv2.threshold(value, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = value < min(otsu, 110)
    reddish = (r - np.minimum(g, b)) > 40
    return (dark & ~reddish).astype(np.float32)
