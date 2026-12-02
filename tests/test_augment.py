import numpy as np

from ecgimg.augment import augment, random_crop


def _sample(h=400, w=600):
    img = np.full((h, w, 3), 255, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    ys = (h / 2 + 60 * np.sin(np.linspace(0, 12, w))).astype(int)
    for x, y in enumerate(ys):
        img[y - 1:y + 2, x] = 0
        mask[y - 1:y + 2, x] = 255
    return img, mask


def test_geometry_keeps_mask_aligned():
    img, mask = _sample()
    rng = np.random.default_rng(3)
    hits = []
    for _ in range(10):
        a, m = augment(img, mask, rng)
        on = m > 127
        if on.sum() == 0:
            continue
        gray = a.mean(axis=2)
        # mask pixels must sit on dark (trace) pixels relative to the image's own background
        hits.append((gray[on] < np.median(gray) - 20).mean())
    assert np.mean(hits) >= 0.8


def test_shapes_and_dtypes_preserved():
    img, mask = _sample()
    a, m = augment(img, mask, np.random.default_rng(0))
    assert a.shape == img.shape and a.dtype == np.uint8
    assert m.shape == mask.shape and m.dtype == np.uint8
    assert set(np.unique(m)) <= {0, 255}


def test_deterministic_with_seed():
    img, mask = _sample()
    a1, m1 = augment(img, mask, np.random.default_rng(7))
    a2, m2 = augment(img, mask, np.random.default_rng(7))
    assert np.array_equal(a1, a2) and np.array_equal(m1, m2)


def test_random_crop_returns_size_and_hits_trace():
    img, mask = _sample(800, 1200)
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(20):
        c, cm = random_crop(img, mask, size=256, rng=rng, trace_bias=1.0)
        assert c.shape == (256, 256, 3) and cm.shape == (256, 256)
        hits += cm.max() > 0
    assert hits == 20


def test_random_crop_pads_small_images():
    img, mask = _sample(100, 150)
    c, cm = random_crop(img, mask, size=256, rng=np.random.default_rng(0))
    assert c.shape == (256, 256, 3) and cm.shape == (256, 256)


def test_place_on_background_keeps_trace_only_on_the_page():
    from ecgimg.augment import place_on_background
    img, mask = _sample()
    for seed in range(8):
        rng = np.random.default_rng(seed)
        out, m, page = place_on_background(img, mask, rng)
        assert out.shape == img.shape and m.shape == mask.shape and page.shape == mask.shape
        assert 0.3 <= (page > 0).mean() <= 0.95
        assert not (m[page == 0] > 0).any()                     # no trace label off the sheet
        assert (m > 0).sum() > 0.3 * (mask > 0).sum()           # the trace is still there
        bg = out[page == 0].astype(float)
        assert np.abs(bg - 255).mean() > 20                     # the background is not blank paper


def test_backgrounds_are_varied():
    from ecgimg.augment import place_on_background
    img, mask = _sample()
    means = [place_on_background(img, mask, np.random.default_rng(s))[0][:20, :20].mean() for s in range(12)]
    assert np.std(means) > 10
