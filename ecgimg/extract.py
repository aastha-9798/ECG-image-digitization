"""Read the trace position column by column and convert it to millivolts."""
from __future__ import annotations

import numpy as np


def _runs(on: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def trace_y(prob: np.ndarray, band: tuple[int, int], thr: float = 0.5,
            reach: tuple[int, int] | None = None, skip_edges: int = 0) -> np.ndarray:
    """Trace y (image rows) for every column of `prob` within rows `band`.

    Per column, takes the run of trace pixels closest to the previous column's position, and uses the
    run's middle (where a steep stroke crosses that column). Where a column is a local peak or trough
    (its run reaches beyond both neighbours'), the run's tip is used instead, so QRS peaks survive.
    Columns without trace are linearly interpolated; an empty band gives all NaN.

    `reach` widens the rows searched (tall QRS spikes cross into the neighbouring row's space) while
    the start point still comes from `band`; `skip_edges` drops columns at both panel ends, where
    the printed divider ticks sit.
    """
    top, bottom = reach if reach is not None else band
    sub = prob[top:bottom]
    on = sub > thr
    n = sub.shape[1]
    out = np.full(n, np.nan)
    if not on.any():
        return out
    rows_any = on[band[0] - top: band[1] - top].sum(axis=1)
    if rows_any.sum() == 0:
        return out
    prev = float(np.argmax(rows_any) + band[0] - top)
    lo = np.full(n, np.nan)
    hi = np.full(n, np.nan)
    for x in range(skip_edges, n - skip_edges):
        runs = _runs(on[:, x])
        if not runs:
            continue
        a, b = min(runs, key=lambda r: min(abs(r[0] - prev), abs(r[1] - 1 - prev)))
        lo[x], hi[x] = a, b - 1
        w = sub[a:b, x]
        out[x] = float(np.sum(np.arange(a, b) * w) / (w.sum() + 1e-9))
        prev = out[x]
    half = 1.0  # the tip pixel sits ~1 px beyond the stroke's centre line
    for x in range(n):
        if not np.isfinite(out[x]) or hi[x] - lo[x] < 3:
            continue
        win = slice(max(0, x - 2), min(n, x + 3))
        if lo[x] <= np.nanmin(lo[win]) and lo[x] < out[x] - 1:
            out[x] = lo[x] + half      # peak (up on paper)
        elif hi[x] >= np.nanmax(hi[win]) and hi[x] > out[x] + 1:
            out[x] = hi[x] - half      # trough
    ok = np.isfinite(out)
    if ok.sum() >= 2:
        out = np.interp(np.arange(n), np.flatnonzero(ok), out[ok])
    elif ok.sum() == 1:
        out[:] = out[ok][0]
    return out + top


def to_mv(y: np.ndarray, px_per_mm: float) -> np.ndarray:
    """Rows -> mV at 10 mm/mV (up is positive). Baseline = median; the metric removes offsets anyway."""
    y = np.asarray(y, dtype=float)
    if not np.isfinite(y).any():
        return np.zeros_like(y)
    mv = (np.nanmedian(y) - y) / px_per_mm / 10.0
    mv[~np.isfinite(mv)] = 0.0
    return mv
