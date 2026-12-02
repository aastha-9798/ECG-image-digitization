from pathlib import Path
import numpy as np

import cv2
import pytest

ROOT = Path(__file__).resolve().parent.parent
COMP = ROOT / "data" / "fixtures" / "comp" / "train"
SYNTH = ROOT / "data" / "fixtures" / "synth"
REC = "7663343"  # fs 500, PTB-XL 14823


@pytest.fixture(scope="session")
def comp_clean():
    p = COMP / REC / f"{REC}-0001.png"
    if not p.exists():
        pytest.skip("run scripts/fetch_fixtures.py first")
    return cv2.imread(str(p), cv2.IMREAD_COLOR)


@pytest.fixture(scope="session")
def comp_truth():
    from ecgimg.submission import load_truth
    return load_truth(COMP / REC / f"{REC}.csv", fs=500)


def rotate(img, angle, border=(255, 255, 255)):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderValue=border)


SQUEEZE_AT, SQUEEZE = 0.7, 0.93


def squeeze_right(a, border):
    """Scan-like distortion: everything right of 70% of the width is compressed by 7%."""
    h, w = a.shape[:2]
    k = SQUEEZE_AT * w
    xd = np.arange(w, dtype=np.float32)
    src = np.where(xd < k, xd, k + (xd - k) / SQUEEZE)
    mx = np.tile(src, (h, 1)).astype(np.float32)
    my = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))
    return cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def squeeze_src_x(xd, w):
    k = SQUEEZE_AT * w
    xd = np.asarray(xd, float)
    return np.where(xd < k, xd, k + (xd - k) / SQUEEZE)


def on_background(page, mask=None, scale=0.7, angle=4.0, seed=0):
    """Paste a page onto a busy photo-like background (dark diagonal lines on beige cloth, like a
    tablecloth). Returns (image, page_mask, trace_mask or None)."""
    rng = np.random.default_rng(seed)
    h, w = page.shape[:2]
    bg = np.full((h, w, 3), (120, 150, 165), np.uint8)
    bg = np.clip(bg + rng.normal(0, 12, bg.shape), 0, 255).astype(np.uint8)
    for k in range(-h, w, 90):
        cv2.line(bg, (k, 0), (k + h, h), (60, 40, 30), 6)
        cv2.line(bg, (k + h, 0), (k, h), (60, 40, 30), 6)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    warped = cv2.warpAffine(page, m, (w, h), borderValue=(0, 0, 0))
    region = cv2.warpAffine(np.full((h, w), 255, np.uint8), m, (w, h), flags=cv2.INTER_NEAREST)
    img = np.where(region[..., None] > 0, warped, bg)
    tm = None
    if mask is not None:
        tm = cv2.warpAffine(mask, m, (w, h), flags=cv2.INTER_NEAREST)
    return img, region, tm
