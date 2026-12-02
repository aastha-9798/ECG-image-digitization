"""Find ECGs that appear in two datasets (e.g. competition train vs PTB-XL) by lead-II fingerprints."""
from __future__ import annotations

import numpy as np
from scipy.signal import resample


def fingerprint(lead_ii: np.ndarray, fs: float) -> np.ndarray:
    """10 s of lead II at 100 Hz, z-scored (1000 values)."""
    x = np.nan_to_num(np.asarray(lead_ii, dtype=float))[: int(round(fs * 10))]
    x = resample(x, 1000)
    x = x - x.mean()
    return x / (x.std() + 1e-9)


def match(fps_a: np.ndarray, fps_b: np.ndarray, thresh: float = 0.98) -> list[tuple[int, int, float]]:
    """Pairs (i, j, corr) whose zero-lag correlation exceeds `thresh`; best j per i."""
    corr = (fps_a @ fps_b.T) / fps_a.shape[1]
    out = []
    for i, row in enumerate(corr):
        j = int(np.argmax(row))
        if row[j] > thresh:
            out.append((i, j, float(row[j])))
    return out
