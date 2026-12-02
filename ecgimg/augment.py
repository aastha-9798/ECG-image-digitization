"""Joint image/mask augmentation that makes clean renders look like real scans and phone photos.

Geometric ops are applied identically to image and mask; photometric ops touch the image only.
OpenCV + NumPy only (no albumentations), so the same code runs locally and on Kaggle.
"""
from __future__ import annotations

import cv2
import numpy as np

WHITE = (255, 255, 255)


def _geometric(img, mask, rng):
    h, w = mask.shape
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jitter = 0.06 * min(h, w) * rng.uniform(0, 1)
    dst = src + rng.uniform(-jitter, jitter, size=(4, 2)).astype(np.float32)
    persp = cv2.getPerspectiveTransform(src, dst)
    angle = rng.uniform(-10, 10)
    scale = rng.uniform(0.7, 1.3)
    rot = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale), [0, 0, 1]])
    shift = np.array([[1, 0, rng.uniform(-0.05, 0.05) * w], [0, 1, rng.uniform(-0.05, 0.05) * h], [0, 0, 1]])
    m = shift @ rot @ persp
    img = cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=WHITE)
    mask = cv2.warpPerspective(mask, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    return img, mask


def _shadow(img, rng):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = rng.uniform(0, 2 * np.pi)
    ramp = (np.cos(a) * xx / w + np.sin(a) * yy / h)
    ramp = (ramp - ramp.min()) / (np.ptp(ramp) + 1e-6)
    strength = rng.uniform(0.2, 0.6)
    return img * (1 - strength * ramp)[..., None]


def _blots(img, rng):
    h, w = img.shape[:2]
    layer = np.zeros((h, w), np.float32)
    for _ in range(rng.integers(1, 4)):
        c = (int(rng.uniform(0, w)), int(rng.uniform(0, h)))
        ax = (int(rng.uniform(0.03, 0.15) * w), int(rng.uniform(0.03, 0.15) * h))
        cv2.ellipse(layer, c, ax, rng.uniform(0, 180), 0, 360, 1.0, -1)
    layer = cv2.GaussianBlur(layer, (0, 0), max(2.0, 0.01 * w))
    tint = np.array([rng.uniform(120, 200), rng.uniform(140, 210), rng.uniform(170, 230)], np.float32)
    alpha = rng.uniform(0.2, 0.5) * layer[..., None]
    return img * (1 - alpha) + tint * alpha


def _creases(img, rng):
    h, w = img.shape[:2]
    out = img.copy()
    for _ in range(rng.integers(1, 4)):
        if rng.random() < 0.5:
            x = int(rng.uniform(0.1, 0.9) * w)
            out[:, max(0, x - 1):x + 1] *= rng.uniform(0.75, 0.9)
        else:
            y = int(rng.uniform(0.1, 0.9) * h)
            out[max(0, y - 1):y + 1, :] *= rng.uniform(0.75, 0.9)
    return out


def _photometric(img, rng):
    x = img.astype(np.float32)
    x = x * rng.uniform(0.75, 1.15) + rng.uniform(-25, 20)                    # brightness / contrast
    x = x * np.array([rng.uniform(0.85, 1.0), rng.uniform(0.9, 1.0), rng.uniform(0.95, 1.1)])  # colour temperature (BGR)
    if rng.random() < 0.5:
        x = _shadow(x, rng)
    if rng.random() < 0.3:
        x = _blots(x, rng)
    if rng.random() < 0.3:
        x = _creases(x, rng)
    if rng.random() < 0.5:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 1.2))
    if rng.random() < 0.5:
        x = x + rng.normal(0, rng.uniform(2, 10), x.shape)
    x = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < 0.2:
        x = cv2.cvtColor(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if rng.random() < 0.6:
        ok, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 96))])
        x = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return x


# ---- photos: the sheet lying on a table, cloth, desk or in front of a screen ----------------------

def _bg_wood(h, w, rng):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    f = rng.uniform(0.02, 0.08)
    warp = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 25) * 60
    grain = np.sin((xx + warp) * f + rng.uniform(0, 6)) * 0.5 + 0.5
    fine = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigmaX=8, sigmaY=0.5)
    t = 0.6 * grain + 0.4 * (fine - fine.min()) / (np.ptp(fine) + 1e-6)
    base = np.array([rng.uniform(30, 90), rng.uniform(50, 110), rng.uniform(80, 170)], np.float32)
    img = base * (0.55 + 0.6 * t[..., None])
    if rng.random() < 0.5:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        img = cv2.resize(img, (w, h))
    return img


def _bg_cloth(h, w, rng):
    img = np.empty((h, w, 3), np.float32)
    img[:] = rng.uniform(80, 200, 3)
    colour = tuple(float(c) for c in rng.uniform(20, 120, 3))
    step = int(rng.uniform(25, 120))
    thick = int(rng.integers(1, 8))
    kind = rng.integers(3)
    for k in range(-h - w, w + h, step):
        if kind in (0, 2):
            cv2.line(img, (k, 0), (k + h, h), colour, thick)
            cv2.line(img, (k + h, 0), (k, h), colour, thick)
        if kind in (1, 2):
            cv2.line(img, (k, 0), (k, h), colour, thick)
            cv2.line(img, (0, k), (w, k), colour, thick)
    return img + rng.normal(0, rng.uniform(3, 15), img.shape)


def _bg_clutter(h, w, rng):
    img = np.empty((h, w, 3), np.float32)
    img[:] = rng.uniform(40, 220, 3)
    for _ in range(rng.integers(5, 25)):           # cables, pens, edges of objects: dark curvy strokes
        pts = np.cumsum(rng.normal(0, rng.uniform(10, 60), (int(rng.integers(3, 12)), 2)), axis=0)
        pts = (pts + [rng.uniform(0, w), rng.uniform(0, h)]).astype(np.int32)
        col = tuple(float(c) for c in rng.uniform(0, 120, 3))
        cv2.polylines(img, [pts], False, col, int(rng.integers(1, 10)))
    for _ in range(rng.integers(0, 6)):           # blocks: a monitor bezel, a keyboard, a shadow
        x, y = int(rng.uniform(0, w)), int(rng.uniform(0, h))
        cv2.rectangle(img, (x, y), (x + int(rng.uniform(0.05, 0.5) * w), y + int(rng.uniform(0.05, 0.5) * h)),
                      tuple(float(c) for c in rng.uniform(0, 255, 3)), -1)
    return cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 2.5))


def _background(h, w, rng):
    # built at half size (textures are coarse; keeps training data loading fast), then upscaled
    sh, sw = max(8, h // 2), max(8, w // 2)
    kind = rng.integers(3)
    bg = (_bg_wood, _bg_cloth, _bg_clutter)[kind](sh, sw, rng)
    if rng.random() < 0.5:
        bg = _bg_clutter(sh, sw, rng) * 0.4 + bg * 0.6
    bg = cv2.resize(np.clip(bg, 0, 255).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return bg


def place_on_background(image: np.ndarray, mask: np.ndarray, rng: np.random.Generator
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The page shrunk, tilted and seen in perspective, lying on a busy background (wood, patterned
    cloth, desk clutter). Returns (image, trace mask, page mask). Trace labels exist only on the sheet,
    so the model learns that dark lines off the paper are not ECG."""
    h, w = mask.shape
    scale = rng.uniform(0.6, 0.92)
    pw, ph = w * scale, h * scale
    cx, cy = w / 2 + rng.uniform(-1, 1) * (w - pw) / 2, h / 2 + rng.uniform(-1, 1) * (h - ph) / 2
    corners = np.float32([[cx - pw / 2, cy - ph / 2], [cx + pw / 2, cy - ph / 2],
                          [cx + pw / 2, cy + ph / 2], [cx - pw / 2, cy + ph / 2]])
    corners += rng.uniform(-0.05, 0.05, (4, 2)).astype(np.float32) * [pw, ph]
    a = np.deg2rad(rng.uniform(-8, 8))
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    corners = (corners - [cx, cy]) @ rot.T + [cx, cy]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    m = cv2.getPerspectiveTransform(src, corners.astype(np.float32))
    page = cv2.warpPerspective(np.full((h, w), 255, np.uint8), m, (w, h), flags=cv2.INTER_NEAREST)
    sheet = cv2.warpPerspective(image, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=WHITE)
    tmask = cv2.warpPerspective(mask, m, (w, h), flags=cv2.INTER_NEAREST)
    bg = _background(h, w, rng)
    if rng.random() < 0.5:   # soft shadow under the sheet
        sh = cv2.GaussianBlur(cv2.warpAffine(page, np.float32([[1, 0, rng.uniform(5, 25)], [0, 1, rng.uniform(5, 25)]]),
                                             (w, h)).astype(np.float32) / 255, (0, 0), 12)
        bg = bg * (1 - 0.5 * sh[..., None])
    on = page[..., None] > 0
    out = np.where(on, sheet.astype(np.float32), bg).astype(np.uint8)
    tmask = np.where(page > 0, tmask, 0).astype(np.uint8)
    return out, tmask, page


PHOTO_P = 0.5   # share of training samples shown as a photo of the sheet on a background


def augment(image: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if rng.random() < PHOTO_P:
        img, m, _ = place_on_background(image, mask, rng)
    else:
        img, m = _geometric(image, mask, rng)
    img = _photometric(img, rng)
    m = np.where(m > 127, 255, 0).astype(np.uint8)
    return img, m


def random_crop(image: np.ndarray, mask: np.ndarray, size: int, rng: np.random.Generator,
                trace_bias: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    h, w = mask.shape
    if h < size or w < size:
        ph, pw = max(0, size - h), max(0, size - w)
        image = cv2.copyMakeBorder(image, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=WHITE)
        mask = cv2.copyMakeBorder(mask, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
        h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(ys) and rng.random() < trace_bias:
        i = rng.integers(len(ys))
        cy, cx = ys[i], xs[i]
        y0 = int(np.clip(cy - rng.integers(size // 4, 3 * size // 4), 0, h - size))
        x0 = int(np.clip(cx - rng.integers(size // 4, 3 * size // 4), 0, w - size))
    else:
        y0, x0 = int(rng.integers(0, h - size + 1)), int(rng.integers(0, w - size + 1))
    return image[y0:y0 + size, x0:x0 + size].copy(), mask[y0:y0 + size, x0:x0 + size].copy()
