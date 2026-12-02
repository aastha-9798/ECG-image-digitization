import numpy as np

from ecgimg.extract import to_mv, trace_y


def _canvas(h=200, w=300):
    return np.zeros((h, w), np.float32)


def test_tall_spike_beyond_band_is_followed():
    p = _canvas()
    p[100:102, :] = 1          # baseline at y=100
    p[20:102, 150] = 1         # QRS stroke up to y=20, above the nominal band
    p[20:22, 149:152] = 1
    y = trace_y(p, (60, 140), reach=(10, 190))
    assert y[150] < 30


def test_neighbour_row_is_not_grabbed():
    p = _canvas()
    p[100:102, :] = 1
    p[30:32, :] = 1            # trace of the row above, inside the reach window
    y = trace_y(p, (60, 140), reach=(10, 190))
    assert np.all(np.abs(y - 100.5) < 2)


def test_separator_tick_at_panel_start_is_ignored():
    p = _canvas()
    p[100:102, :] = 1
    p[80:121, 0:2] = 1         # vertical divider tick at the panel's first columns
    y = trace_y(p, (60, 140), skip_edges=3)
    assert np.all(np.abs(y - 100.5) < 2)


def test_to_mv_scale():
    y = np.array([100.0, 100.0, 60.0, 100.0])   # 40 px up at 4 px/mm = 10 mm = 1 mV
    mv = to_mv(y, px_per_mm=4.0)
    assert np.isclose(mv[2] - mv[0], 1.0)


def _draw(ys, h=200, thick=3):
    """Rasterise a polyline y(x) the way a plotter does: connect consecutive points."""
    import cv2
    p = np.zeros((h, len(ys)), np.uint8)
    pts = np.stack([np.arange(len(ys)), np.round(ys)], 1).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(p, [pts], False, 255, thick)
    return (p > 0).astype(np.float32)


def test_sharp_qrs_is_smooth_and_keeps_peak():
    x = np.arange(300)
    ys = 120 - 90 * np.exp(-((x - 150) / 3.0) ** 2) + 20 * np.exp(-((x - 158) / 2.0) ** 2)
    y = trace_y(_draw(ys), (60, 160), reach=(0, 200))
    assert abs(y.min() - ys.min()) < 4                     # peak kept
    assert abs(y.max() - ys.max()) < 4                     # S wave kept
    err = (y - ys) - np.median(y - ys)                     # cv2 thick lines sit ~1 px off-centre (constant)
    assert np.abs(err).mean() < 2.0                        # 3-px strokes blur steep slopes by ~1.5 columns
    d = np.diff(y[140:165])
    assert (np.diff(np.sign(d[np.abs(d) > 1])) != 0).sum() <= 3   # no zig-zag


def test_peak_is_not_widened_by_thick_line():
    x = np.arange(300)
    ys = 120 - 80 * np.exp(-((x - 150) / 4.0) ** 2)
    y = trace_y(_draw(ys, thick=3), (60, 160), reach=(0, 200))
    near_tip = np.sum(np.abs(y[140:161] - y.min()) < 2)
    assert near_tip <= 2   # true curve is within 2 px of its minimum on ~1-2 columns only
