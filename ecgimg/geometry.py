"""Page geometry: scale (px per mm), skew, the four trace rows, and where the 10 s rhythm strip starts and ends."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

LETTER_LANDSCAPE_MM = 279.4
PULSE_MM = 5.0          # calibration pulse: 0.2 s at 25 mm/s
PULSE_HEIGHT_MM = 10.0  # 1 mV at 10 mm/mV
RHYTHM_MM = 250.0       # 10 s at 25 mm/s
EVEN_PX = 1.5           # grid lines all within this of a straight fit: page is evenly scaled
SMOOTH_LINES = 3        # grid lines averaged when following uneven paper stretch


def _autocorr(profile: np.ndarray) -> np.ndarray:
    p = profile - gaussian_filter1d(profile, 25)
    p = p - p.mean()
    f = np.fft.rfft(p, n=2 * len(p))
    ac = np.fft.irfft(f * np.conj(f))[: len(p)]
    return ac / (ac[0] + 1e-12)


def _refine_peak(ac: np.ndarray, i: int) -> float:
    if 0 < i < len(ac) - 1:
        a, b, c = ac[i - 1], ac[i], ac[i + 1]
        d = a - 2 * b + c
        if d != 0:
            return i + 0.5 * (a - c) / d
    return float(i)


def estimate_px_per_mm(image: np.ndarray) -> float:
    """Grid period from the autocorrelation of column/row darkness profiles (5 mm major lines).

    Falls back to page width / 279.4 mm (landscape US Letter) when no clear grid period exists.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) if image.ndim == 3 else image.astype(np.float32)
    h, w = gray.shape
    dark = 255.0 - gray
    acx = _autocorr(dark[h // 4: 3 * h // 4].mean(axis=0))
    acy = _autocorr(dark[:, w // 8: 7 * w // 8].mean(axis=1))
    n = min(len(acx), len(acy))
    ac = (acx[:n] + acy[:n]) / 2
    lo, hi = 12, min(220, n - 2)
    if hi <= lo:
        return w / LETTER_LANDSCAPE_MM
    peaks, _ = find_peaks(ac[:hi + 1])
    peaks = peaks[peaks >= lo]
    if len(peaks) == 0 or ac[peaks].max() < 0.05:
        return w / LETTER_LANDSCAPE_MM
    best = ac[peaks].max()
    p5 = int(peaks[ac[peaks] >= 0.8 * best][0])
    # refine with the furthest clean multiple of the 5 mm period
    lag, k_used = _refine_peak(ac, p5), 1
    for k in range(2, 9):
        j = int(round(k * lag / k_used))
        if j + 3 >= n:
            break
        win = ac[j - 3: j + 4]
        jj = j - 3 + int(np.argmax(win))
        if ac[jj] < 0.5 * ac[p5]:
            break
        lag, k_used = _refine_peak(ac, jj), k
    period5 = lag / k_used
    px = period5 / 5.0
    if not 1.5 <= px <= 40:
        return w / LETTER_LANDSCAPE_MM
    return float(px)


def _rotate(a: np.ndarray, angle: float, interp=cv2.INTER_LINEAR, border=0):
    h, w = a.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(a, m, (w, h), flags=interp, borderValue=border)


def _sharpness(prob_small: np.ndarray, angle: float) -> float:
    proj = _rotate(prob_small, -angle).sum(axis=1)
    return float((proj ** 2).sum())


def _baseline_tilt(mask: np.ndarray) -> float:
    """Residual tilt (deg, CCW positive) from each trace row's baseline height at its left vs right end."""
    rows = find_rows(mask)
    angles = []
    for top, bottom in rows:
        ys, xs = np.nonzero(mask[top:bottom] > 0.5)
        if len(xs) < 50:
            continue
        lo, hi = np.percentile(xs, [5, 95])
        span = hi - lo
        left = ys[xs < lo + span / 3]
        right = ys[xs > hi - span / 3]
        if len(left) < 10 or len(right) < 10:
            continue
        slope = (np.median(right) - np.median(left)) / (span * 2 / 3)
        angles.append(-np.degrees(np.arctan(slope)))
    return float(np.median(angles)) if angles else 0.0


def _grid_tilt(image: np.ndarray, span: float = 0.75, step: float = 0.02) -> float | None:
    """Residual tilt (deg, CCW positive): the angle at which the page's horizontal grid lines give the
    sharpest row profile. Thin, page-wide grid lines make this sensitive to hundredths of a degree.
    Returns None when the profile barely changes with angle (no visible grid)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape
    f = min(1.0, 1200 / w)
    dark = 255.0 - cv2.resize(gray, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA).astype(np.float32)
    dark -= cv2.GaussianBlur(dark, (0, 0), 6)           # keep thin lines, drop shading
    dark = np.clip(dark, 0, None)
    angles = np.arange(-span, span + 1e-9, step)
    scores = np.array([float((_rotate(dark, -a).sum(axis=1) ** 2).sum()) for a in angles])
    if scores.max() <= 0 or (scores.max() - scores.min()) / scores.max() < 0.01:
        return None
    i = int(np.argmax(scores))
    if 0 < i < len(scores) - 1:  # parabolic refinement
        y0, y1, y2 = scores[i - 1], scores[i], scores[i + 1]
        d = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / d if d != 0 else 0.0
        return float(angles[i] + off * step)
    return float(angles[i])


def deskew(image: np.ndarray, mask: np.ndarray, max_angle: float = 12.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Find the page tilt and undo it. Returns (image, mask, angle), angle in degrees, CCW positive.

    Coarse: the angle at which the trace rows' horizontal projection is sharpest.
    Fine: the remaining slope of long grid lines (Hough); without a visible grid, the rows' baselines.
    """
    h, w = mask.shape
    scale = min(1.0, 800 / w)
    small = cv2.resize(mask.astype(np.float32), (max(1, int(w * scale)), max(1, int(h * scale))),
                       interpolation=cv2.INTER_AREA)
    if small.sum() == 0:
        return image, mask, 0.0
    coarse = np.arange(-max_angle, max_angle + 1e-6, 0.5)
    angle = float(coarse[int(np.argmax([_sharpness(small, a) for a in coarse]))])
    img0 = _rotate(image, -angle, border=(255, 255, 255)) if angle else image
    fine = _grid_tilt(img0)
    if fine is None:
        fine = _baseline_tilt(_rotate(mask.astype(np.float32), -angle) if angle else mask.astype(np.float32))
    angle += fine
    if abs(angle) < 0.02:
        return image, mask, angle
    img = _rotate(image, -angle, border=(255, 255, 255))
    msk = _rotate(mask.astype(np.float32), -angle)
    return img, msk, angle


def _row_peaks(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Candidate trace rows: peaks of the trace's horizontal projection (positions, heights / max)."""
    h, w = mask.shape
    # the middle half of the width: every row crosses it, stray marks at the page edges do not
    centre = mask[:, w // 4: 3 * w // 4] > 0.5
    proj = gaussian_filter1d(centre.sum(axis=1).astype(float), max(2.0, h / 300))
    if proj.max() <= 0:
        return np.array([], int), np.array([])
    peaks, props = find_peaks(proj, distance=max(5, h // 14), height=proj.max() * 0.15)
    return peaks, props["peak_heights"] / proj.max()


def _bands(centres, h: int) -> list[tuple[int, int]]:
    top = np.sort(np.asarray(centres))
    gaps = np.diff(top)
    bands = []
    for i, b in enumerate(top):
        up = gaps[i - 1] / 2 if i > 0 else gaps[0] / 2
        down = gaps[i] / 2 if i < len(gaps) else gaps[-1] / 2
        bands.append((int(max(0, b - up)), int(min(h, b + down))))
    return bands


def find_rows(mask: np.ndarray, n_rows: int = 4) -> list[tuple[int, int]]:
    """The n strongest trace rows as (top, bottom) pixel bands, top to bottom."""
    peaks, heights = _row_peaks(mask)
    if len(peaks) < n_rows:
        return []
    return _bands(peaks[np.argsort(heights)[::-1][:n_rows]], mask.shape[0])


EVEN_ROWS = 1.35     # printed rows are evenly spaced: largest gap / smallest gap at most this
STRONG_ROW = 0.5     # a row's projection peak is at least this fraction of the strongest


def _spread(c) -> float:
    g = np.diff(np.sort(c))
    return float(g.max() / g.min()) if len(g) and g.min() > 0 else np.inf


def _even(c) -> bool:
    return _spread(c) <= EVEN_ROWS


def find_layout(mask: np.ndarray) -> list[tuple[int, int]]:
    """Rows of a 3x4 printout: 4 bands (with a rhythm strip) or 3 (without), top to bottom; [] if neither.
    Rows must be evenly spaced, so a header text line or a stray mark is not taken for a rhythm strip."""
    from itertools import combinations
    peaks, heights = _row_peaks(mask)
    h = mask.shape[0]
    if len(peaks) >= 4:
        top4 = peaks[np.argsort(heights)[::-1][:4]]
        if _even(top4):                      # the usual case: unchanged from find_rows
            return _bands(top4, h)
    strong = [(int(p), float(v)) for p, v in zip(peaks, heights) if v >= STRONG_ROW]
    for n in (4, 3):
        sets = [c for c in combinations(strong, n) if _even([p for p, _ in c])]
        if sets:
            # strongest rows, most evenly spaced
            best = max(sets, key=lambda c: sum(v for _, v in c) - 2 * (_spread([p for p, _ in c]) - 1))
            return _bands([p for p, _ in best], h)
    return _bands(peaks[np.argsort(heights)[::-1][:4]], h) if len(peaks) >= 4 else []


def signal_x_range(mask: np.ndarray, row_band: tuple[int, int], px_per_mm: float) -> tuple[int, int]:
    """Start/end x of the 10 s rhythm strip in `row_band`, skipping the calibration pulse if present."""
    top, bottom = row_band
    band = mask[top:bottom] > 0.5
    cols = band.sum(axis=0)
    xs = np.flatnonzero(cols > 0)
    if len(xs) == 0:
        return 0, 0
    # grow outward from the middle of the strip, bridging gaps under 4 mm (flat or faint stretches);
    # marks beyond the blank page margin (labels, off-page clutter) are never reached
    present = cols > 0
    gap = max(3, int(4 * px_per_mm))
    w = len(cols)
    c = int(xs[np.argmin(np.abs(xs - w / 2))])
    xl = xr = c
    while True:
        nxt = np.flatnonzero(present[max(0, xl - gap):xl])
        if not len(nxt):
            break
        xl = max(0, xl - gap) + int(nxt[0])
    while True:
        nxt = np.flatnonzero(present[xr + 1:xr + 1 + gap])
        if not len(nxt):
            break
        xr = xr + 1 + int(nxt[-1])
    ys, _ = np.nonzero(band)
    baseline = np.median(ys)
    a, b = xl + int(1 * px_per_mm), xl + int(4 * px_per_mm)
    seg = band[:, a:b]
    has_pulse = False
    if seg.any():
        top_y = np.array([np.flatnonzero(c)[0] if c.any() else np.nan for c in seg.T])
        lift = (baseline - np.nanmedian(top_y)) / px_per_mm
        has_pulse = abs(lift - PULSE_HEIGHT_MM) < 3.0
    x0 = xl + int(round(PULSE_MM * px_per_mm)) if has_pulse else xl
    # some printers put the pulse at the right end instead: plateau ~10 mm up over the last few mm
    seg = band[:, max(x0, xr - int(4 * px_per_mm)):max(x0, xr - int(1 * px_per_mm))]
    if seg.any():
        top_y = np.array([np.flatnonzero(c)[0] if c.any() else np.nan for c in seg.T])
        if abs((baseline - np.nanmedian(top_y)) / px_per_mm - PULSE_HEIGHT_MM) < 3.0:
            right = present[:max(x0, xr - int(round(PULSE_MM * px_per_mm)))]
            xr = int(np.flatnonzero(right)[-1]) if right.any() else xr
    return x0, xr


def _line_profile(image: np.ndarray, band: tuple[int, int], px_per_mm: float) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    dark = 255.0 - gray[band[0]:band[1]].astype(np.float32)
    prof = dark.mean(axis=0).astype(float)
    return prof - gaussian_filter1d(prof, 2.0 * px_per_mm)


def _peak_near(prof: np.ndarray, x: float, half: float) -> tuple[float, float] | None:
    a, b = int(max(1, round(x - half))), int(min(len(prof) - 1, round(x + half) + 1))
    if b - a < 3:
        return None
    i = a + int(np.argmax(prof[a:b]))
    if i <= a or i >= b - 1:
        return None  # maximum on the window edge: not a line centre
    return _refine_peak(prof, i), float(prof[i])


def grid_lines(image: np.ndarray, band: tuple[int, int], px_per_mm: float,
               anchor_x: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Positions (px) of the 5 mm grid lines across `band`, and their index (line number, 0 at the line
    nearest `anchor_x`). Lines are tracked outward from the anchor, each predicted from the local spacing,
    so slow stretching of the paper (scanner feed, curl) is followed instead of averaged away."""
    prof = _line_profile(image, band, px_per_mm)
    w = len(prof)
    p5 = 5.0 * px_per_mm
    if anchor_x is None:
        anchor_x = w / 2
    start = _peak_near(prof, anchor_x, 0.55 * p5)
    if start is None:
        return np.array([]), np.array([])
    floor = 0.25 * start[1]
    pos, idx = [start[0]], [0]
    for direction in (1, -1):
        x, spacing, k, misses = start[0], p5, 0, 0
        while 0 < x + direction * spacing < w - 1 and misses < 3:
            k += direction
            guess = x + direction * spacing
            hit = _peak_near(prof, guess, 0.3 * p5)
            if hit is None or hit[1] < floor:
                x, misses = guess, misses + 1
                continue
            step = abs(hit[0] - x) / (misses + 1)
            if 0.85 * p5 <= step <= 1.15 * p5:
                spacing = 0.6 * spacing + 0.4 * step
                pos.append(hit[0])
                idx.append(k)
                x, misses = hit[0], 0
            else:
                x, misses = guess, misses + 1
    order = np.argsort(pos)
    return np.asarray(pos)[order], np.asarray(idx)[order]


def column_mm(image: np.ndarray, band: tuple[int, int], px_per_mm: float,
              anchor_x: float | None = None) -> np.ndarray:
    """Horizontal paper position (mm) of every image column, measured along `band` with the printed grid.
    Falls back to a uniform scale (x / px_per_mm) when too few grid lines are found."""
    w = image.shape[1]
    x = np.arange(w, dtype=float)
    linear = x / px_per_mm
    pos, idx = grid_lines(image, band, px_per_mm, anchor_x)
    if len(pos) < 8 or (pos[-1] - pos[0]) < 0.4 * w:
        return linear
    mm = 5.0 * idx
    # smooth line-to-line jitter (sub-pixel peak noise) while keeping slow stretching
    slope, icpt = np.polyfit(mm, pos, 1)
    fit = slope * mm + icpt
    res = pos - fit
    if np.abs(res).max() < EVEN_PX:   # evenly spaced: one straight ruler is the most precise
        out = (x - icpt) / slope
        a = int(np.clip(round(anchor_x if anchor_x is not None else w / 2), 0, w - 1))
        return out - out[a] + linear[a]
    k = np.ones(SMOOTH_LINES) / SMOOTH_LINES
    pad = SMOOTH_LINES // 2
    res = np.convolve(np.pad(res, pad, mode="edge"), k, mode="valid")
    pos = fit + res
    out = np.interp(x, pos, mm)
    left, right = x < pos[0], x > pos[-1]
    out[left] = mm[0] - (pos[0] - x[left]) / px_per_mm
    out[right] = mm[-1] + (x[right] - pos[-1]) / px_per_mm
    # same origin as the uniform scale at the anchor, so maps from different rows agree
    a = int(np.clip(round(anchor_x if anchor_x is not None else w / 2), 0, w - 1))
    return out - out[a] + linear[a]


def paper_region(image: np.ndarray) -> np.ndarray:
    """uint8 mask (255 = paper) of the ECG sheet in a photo: the largest bright, low-colour area, with
    grid lines and trace closed over and its outline filled. A page that fills the frame (a scan) gives
    an all-paper mask; so does any image where no clear sheet stands out (fail safe)."""
    h, w = image.shape[:2]
    f = min(1.0, 800 / max(h, w))
    small = cv2.resize(image, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    v, s = hsv[..., 2], hsv[..., 1].astype(np.int32)
    # the middle of the frame is almost always paper: anything about as colourless and as bright counts
    sh, sw = v.shape
    mid = (slice(int(0.35 * sh), int(0.65 * sh)), slice(int(0.35 * sw), int(0.65 * sw)))
    s_ref, v_ref = float(np.median(s[mid])), float(np.median(v[mid]))
    bright = ((v >= 0.6 * v_ref) & (s < s_ref + max(10.0, 0.5 * s_ref))).astype(np.uint8)
    k = max(3, int(0.015 * max(small.shape[:2])) | 1)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=4)
    full = np.full((h, w), 255, np.uint8)
    if n <= 1:
        return full
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[big, cv2.CC_STAT_AREA] < 0.2 * bright.size:
        return full
    cnts, _ = cv2.findContours((lab == big).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    region = np.zeros(small.shape[:2], np.uint8)
    cv2.fillPoly(region, [hull], 255)
    if (region > 0).mean() > 0.9:
        return full
    return cv2.resize(region, (w, h), interpolation=cv2.INTER_NEAREST)


def resolve_scale(px_grid: float, px_strip: float) -> float:
    """The grid period can lock onto a multiple (moire on screen photos makes 10 mm look like 5 mm).
    Low-resolution web images can lock it onto 3 or 4 small squares. When the strip length disagrees with
    the grid but matches a small multiple or fraction of it, take that."""
    if 0.8 <= px_strip / px_grid <= 1.25:
        return px_grid
    for c in [px_grid / f for f in (2, 3, 4)] + [px_grid * f for f in (2, 3, 4)]:
        if abs(px_strip / c - 1) < 0.1:
            return c
    return px_grid
