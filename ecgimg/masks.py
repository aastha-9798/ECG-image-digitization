"""Trace masks from ECG-Image-Kit config JSON (`--store_config 2`).

ECG-Image-Kit stores every point as [y, x] in image pixels, origin top-left
(ecg_plot.py: `yi = height - yi`; `append([yi, xi])`).
"""
from __future__ import annotations

import cv2
import numpy as np


def trace_mask(config: dict, height: int, width: int, thickness: int = 3) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    for lead in config.get("leads", []):
        pts = np.asarray(lead.get("plotted_pixels", []), dtype=float)
        if len(pts) < 2:
            continue
        xy = np.round(pts[:, ::-1]).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(mask, [xy], isClosed=False, color=255, thickness=thickness, lineType=cv2.LINE_8)
    return mask


def lead_boxes(config: dict) -> dict[str, tuple[int, int, int, int]]:
    """lead name -> (x0, y0, x1, y1)."""
    out = {}
    for lead in config.get("leads", []):
        box = lead.get("lead_bounding_box")
        if not box:
            continue
        pts = np.asarray([box[k] for k in sorted(box, key=int)], dtype=float)
        ys, xs = pts[:, 0], pts[:, 1]
        out[lead["lead_name"]] = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    return out
