"""Image -> 12 lead signals (mV). Shared by approach A (classical mask) and B (U-Net mask)."""
from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

from ecgimg import geometry
from ecgimg.extract import to_mv, trace_y
from ecgimg.leads import LEADS, PANEL_GRID, PANEL_SECONDS, RHYTHM_LEAD, n_samples

MAX_SIDE = 2500
MM_PER_S = 25.0
EDGE_MM = 0.3      # divider ticks at panel ends (only the classical mask sees them)
REACH = 0.9        # search up to 90% of the way to the neighbouring row's baseline


def _reach(rows: list[tuple[int, int]], height: int) -> list[tuple[int, int]]:
    """Search windows wider than the row bands, so tall spikes that cross the midline are still followed."""
    out = []
    for top, bottom in rows:
        half = (bottom - top) / 2
        extra = (2 * REACH - 1) * half
        out.append((int(max(0, top - extra)), int(min(height, bottom + extra))))
    return out


def _zeros(fs: float) -> dict[str, np.ndarray]:
    return {lead: np.zeros(n_samples(lead, fs)) for lead in LEADS}


def _resample(mv: np.ndarray, t_cols: np.ndarray, n: int, fs: float) -> np.ndarray:
    """Column values at times `t_cols` (s, increasing) -> n samples at fs."""
    return np.interp(np.arange(n) / fs, t_cols, mv) if len(mv) >= 2 else np.zeros(n)


def _cols(mm: np.ndarray, a_mm: float, b_mm: float) -> tuple[int, int]:
    return int(np.searchsorted(mm, a_mm)), int(np.searchsorted(mm, b_mm))


FULL, NO_STRIP = "3x4 + rhythm strip", "3x4"


def digitize(image: np.ndarray, prob_fn: Callable[[np.ndarray], np.ndarray], fs: float,
             max_side: int = MAX_SIDE) -> dict[str, np.ndarray]:
    """Always returns all 12 leads with the competition's exact lengths and finite values."""
    return digitize_report(image, prob_fn, fs, max_side)[0]


def digitize_report(image: np.ndarray, prob_fn: Callable[[np.ndarray], np.ndarray], fs: float,
                    max_side: int = MAX_SIDE) -> tuple[dict[str, np.ndarray], dict]:
    """Like `digitize`, plus what happened: ok, layout found, a message, flat (unrecovered) leads,
    and the seconds of signal recovered per lead."""
    try:
        out, layout, msg = _digitize(image, prob_fn, fs, max_side)
    except Exception as e:  # never crash the caller; say why instead
        out, layout, msg = _zeros(fs), None, f"Digitizing failed ({type(e).__name__}: {e})."
    flat = [lead for lead in LEADS if np.ptp(out[lead]) < 1e-6]
    seconds = {lead: 0.0 if lead in flat else
               (PANEL_SECONDS if lead != RHYTHM_LEAD or layout == NO_STRIP else 10.0) for lead in LEADS}
    if layout and len(flat) == len(LEADS):
        msg = "The layout was found, but no trace could be read from it."
    return out, {"ok": layout is not None and len(flat) < len(LEADS), "layout": layout, "message": msg,
                 "flat": flat, "seconds": seconds}


def _digitize(image, prob_fn, fs, max_side):
    h, w = image.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        image = cv2.resize(image, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    prob = prob_fn(image).astype(np.float32)
    # photos: ignore everything off the sheet (cloth, desk, monitor stand), for the trace and the grid
    paper = geometry.paper_region(image) > 0
    prob[~paper] = 0
    image = np.where(paper[..., None], image, np.uint8(255))
    image, prob, _ = geometry.deskew(image, prob)
    px_grid = geometry.estimate_px_per_mm(image)
    rows = geometry.find_layout(prob)
    layout = FULL if len(rows) == 4 else NO_STRIP   # 3 rows: a plain 3x4 printout, no rhythm strip
    if len(rows) not in (3, 4):
        return _zeros(fs), None, ("Could not find the ECG rows: expected 3 rows of 4 leads "
                                  "(with or without a 10 s rhythm strip below).")
    ref = 3 if layout == FULL else 1             # the row that sets the 250 mm (10 s) ruler

    def span(px):
        """x range covering the full 10 s: the rhythm strip, or else the lead rows (median of three)."""
        if layout == FULL:
            return geometry.signal_x_range(prob, rows[3], px)
        xs = np.array([geometry.signal_x_range(prob, band, px) for band in rows])
        starts[:] = xs[:, 0]
        return int(np.median(xs[:, 0])), int(np.median(xs[:, 1]))

    starts = np.zeros(len(rows), int)   # per-row signal start (after a calibration pulse, where one is seen)
    x0, x1 = span(px_grid)
    px_fixed = geometry.resolve_scale(px_grid, (x1 - x0) / geometry.RHYTHM_MM)
    if px_fixed != px_grid:                      # grid period locked onto a multiple (moire)
        px_grid = px_fixed
        x0, x1 = span(px_grid)
    px_x = (x1 - x0) / geometry.RHYTHM_MM
    if not 0.8 <= px_x / px_grid <= 1.25:       # strip looks cut or merged: trust the grid instead
        x1 = x0 + int(round(geometry.RHYTHM_MM * px_grid))
        px_x = px_grid
    px_y = px_grid if 0.9 <= px_grid / px_x <= 1.1 else px_x
    if layout == NO_STRIP:
        # a row whose own start sits right of the shared one has a calibration pulse there: not signal
        for (top, bottom), st in zip(rows, starts):
            if x0 < st <= x0 + 3 * geometry.PULSE_MM * px_x:   # pulse plus a short lead-in
                prob[top:bottom, x0:st] = 0
    reach = _reach(rows, prob.shape[0])
    # a paper ruler per row, from the printed grid: follows uneven stretching of scans and prints
    anchor = (x0 + x1) / 2
    mm = [geometry.column_mm(image, band, px_x, anchor) for band in reach]
    m0, m1 = mm[ref][min(x0, len(mm[ref]) - 1)], mm[ref][min(x1, len(mm[ref]) - 1)]
    if abs((m1 - m0) / geometry.RHYTHM_MM - 1) <= 0.02:
        m0 = (m0 + m1) / 2 - geometry.RHYTHM_MM / 2   # line thickness pushes both ends out equally
    out = _zeros(fs)
    panel_mm = PANEL_SECONDS * MM_PER_S
    half_px = 0.5 / px_x
    edge = max(1, int(round(EDGE_MM * px_x)))
    for r, names in enumerate(PANEL_GRID):
        for k, lead in enumerate(names):
            if lead == RHYTHM_LEAD and layout == FULL:
                continue  # lead II is read from the rhythm strip
            start = m0 + k * panel_mm
            xa, xb = _cols(mm[r], start, start + panel_mm)
            y = trace_y(prob[:, xa:xb], rows[r], reach=reach[r], skip_edges=edge)
            t = (mm[r][xa:xb] + half_px - start) / MM_PER_S
            n = n_samples(lead, fs) if lead != RHYTHM_LEAD else n_samples("I", fs)
            out[lead][:n] = _resample(to_mv(y, px_y), t, n, fs)   # II here: its 2.5 s panel only
    for lead in LEADS:
        out[lead] = np.nan_to_num(out[lead], nan=0.0, posinf=0.0, neginf=0.0)
    if layout == NO_STRIP:
        return out, layout, "Found a 3x4 layout without a rhythm strip: lead II has its 2.5 s panel only."
    xa, xb = _cols(mm[3], m0, m0 + geometry.RHYTHM_MM)
    y = trace_y(prob[:, xa:xb], rows[3], reach=reach[3], skip_edges=edge)
    t = (mm[3][xa:xb] + half_px - m0) / MM_PER_S
    out[RHYTHM_LEAD] = _resample(to_mv(y, px_y), t, n_samples(RHYTHM_LEAD, fs), fs)
    for lead in LEADS:
        out[lead] = np.nan_to_num(out[lead], nan=0.0, posinf=0.0, neginf=0.0)
    return out, layout, "Found a 3x4 layout with a 10 s rhythm strip."
