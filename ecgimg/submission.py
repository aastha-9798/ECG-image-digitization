"""Competition data contract: read ground truth, write submission rows."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import cv2

import numpy as np
import pandas as pd

from ecgimg.leads import LEADS, n_samples


def load_truth(csv_path: str | Path, fs: float) -> dict[str, np.ndarray]:
    """Read `train/[id]/[id].csv`.

    The CSV has floor(fs*10) rows for every lead; lead II is fully filled, every other lead is NaN
    outside the 2.5 s window it is printed in (checked on fixtures). We return each lead cropped to
    its non-NaN span, i.e. exactly what the competition scores.
    """
    df = pd.read_csv(csv_path)
    out = {}
    for lead in LEADS:
        v = df[lead].to_numpy(dtype=float)
        idx = np.flatnonzero(np.isfinite(v))
        seg = v[idx.min(): idx.max() + 1] if idx.size else np.zeros(n_samples(lead, fs))
        out[lead] = _fit_length(seg, n_samples(lead, fs))
    return out


def _fit_length(x: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if len(x) >= n:
        return x[:n].copy()
    pad = x[-1] if len(x) else 0.0
    return np.concatenate([x, np.full(n - len(x), pad)])


def to_rows(base_id: str, signals: dict[str, np.ndarray], fs: float) -> pd.DataFrame:
    """Submission rows `{base_id}_{row_id}_{lead}` -> value (mV) with exact lengths and no NaN/inf."""
    ids, vals = [], []
    for lead in LEADS:
        n = n_samples(lead, fs)
        x = _fit_length(signals.get(lead, np.zeros(n)), n)
        x[~np.isfinite(x)] = 0.0
        ids.extend(f"{base_id}_{i}_{lead}" for i in range(n))
        vals.append(x)
    return pd.DataFrame({"id": ids, "value": np.concatenate(vals)})


def make_submission(test_csv: Path, image_dir: Path, prob_fn: Callable[[np.ndarray], np.ndarray],
                    log=print) -> pd.DataFrame:
    """Digitize every test image; one bad image becomes zeros instead of failing the run."""
    from ecgimg.digitize import digitize
    test = pd.read_csv(test_csv)
    parts, failed, t0 = [], 0, time.time()
    fs_by_id = test.groupby("id")["fs"].first()
    for k, (base_id, fs) in enumerate(fs_by_id.items()):
        try:
            img = cv2.imread(str(image_dir / f"{base_id}.png"), cv2.IMREAD_COLOR)
            sig = digitize(img, prob_fn, float(fs))
        except Exception as e:  # never fail the whole run for one image
            failed += 1
            log(f"failed {base_id}: {e!r}")
            sig = {lead: np.zeros(n_samples(lead, float(fs))) for lead in LEADS}
        parts.append(to_rows(str(base_id), sig, float(fs)))
        if k % 50 == 0:
            log(f"{k + 1}/{len(fs_by_id)} images, {(time.time() - t0) / (k + 1):.1f} s/image")
    sub = pd.concat(parts, ignore_index=True)
    log(f"done: {len(fs_by_id)} images, {failed} failed, {(time.time() - t0) / max(1, len(fs_by_id)):.1f} s/image")
    return sub
