"""Score a digitizer on real competition train images, per image type."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from ecgimg.digitize import digitize
from ecgimg.metric import record_snr_db
from ecgimg.submission import load_truth

VARIANTS = {
    "0001": "synthetic (no print)",
    "0003": "colour scan",
    "0004": "B/W scan",
    "0005": "phone photo",
    "0006": "photo of screen",
    "0009": "stained/soaked photo",
    "0010": "damaged photo",
    "0011": "mould, colour scan",
    "0012": "mould, B/W scan",
}


def pick_eval_records(train_csv: pd.DataFrame, exclude: set[str], n: int = 120, seed: int = 0) -> list[str]:
    ids = sorted(str(i) for i in train_csv["id"] if str(i) not in exclude)
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(ids, size=min(n, len(ids)), replace=False).tolist())


def run(records: list[str], root: Path, fs_by_id: dict[str, float],
        prob_fn: Callable[[np.ndarray], np.ndarray], method_name: str, log=print) -> pd.DataFrame:
    rows = []
    for k, rec in enumerate(records):
        fs = fs_by_id[rec]
        truth = load_truth(root / rec / f"{rec}.csv", fs)
        for v, name in VARIANTS.items():
            p = root / rec / f"{rec}-{v}.png"
            if not p.exists():
                continue
            t0 = time.time()
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            snr = record_snr_db(truth, digitize(img, prob_fn, fs), fs) if img is not None else np.nan
            rows.append(dict(record=rec, variant=v, variant_name=name, method=method_name,
                             snr_db=snr, seconds=time.time() - t0))
        if k % 10 == 0:
            log(f"{method_name}: {k + 1}/{len(records)} records")
    return pd.DataFrame(rows)


def _competition_db(snr_db: pd.Series) -> float:
    lin = 10 ** (snr_db.astype(float) / 10)
    return float(10 * np.log10(lin.mean()))


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Per variant: competition-style score (dB of the linear mean), median dB, count, mean seconds."""
    out = []
    groups = list(df.groupby(["variant", "variant_name"])) + [(("ALL", "all image types"), df)]
    for (v, name), g in groups:
        out.append(dict(variant=v, variant_name=name, snr_db_competition=_competition_db(g.snr_db),
                        snr_db_median=float(g.snr_db.median()), n=len(g), seconds=float(g.seconds.mean())))
    return pd.DataFrame(out)
