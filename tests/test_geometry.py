import cv2
import numpy as np

from conftest import rotate
from ecgimg import geometry
from ecgimg.classical import trace_prob

DPI200 = 200 / 25.4  # competition -0001 images: 2200 x 1700 px = US Letter at 200 dpi


def test_px_per_mm_on_render(comp_clean):
    assert abs(geometry.estimate_px_per_mm(comp_clean) / DPI200 - 1) < 0.03


def test_grid_scale_on_grayscale(comp_clean):
    gray = cv2.cvtColor(cv2.cvtColor(comp_clean, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    assert abs(geometry.estimate_px_per_mm(gray) / DPI200 - 1) < 0.05


def test_deskew_recovers_angle(comp_clean):
    img = rotate(comp_clean, 5.0)
    _, _, angle = geometry.deskew(img, trace_prob(img))
    assert abs(angle - 5.0) < 0.5


def test_find_rows_returns_four_bands_in_order(comp_clean):
    rows = geometry.find_rows(trace_prob(comp_clean))
    assert len(rows) == 4
    centres = [(a + b) / 2 for a, b in rows]
    assert centres == sorted(centres)
    # baselines in the 0001 image sit at about y = 710, 990, 1275, 1535 (full resolution)
    for c, ref in zip(centres, [710, 990, 1275, 1535]):
        assert abs(c - ref) < 60


def test_signal_x_range_spans_250mm(comp_clean):
    prob = trace_prob(comp_clean)
    rows = geometry.find_rows(prob)
    x0, x1 = geometry.signal_x_range(prob, rows[3], DPI200)
    assert abs((x1 - x0) / DPI200 - 250) < 4
    assert abs(x0 - 120) < 25  # rhythm strip starts just right of the calibration pulse (~x=120 px)


def test_deskew_leaves_straight_page_alone(comp_clean):
    _, _, angle = geometry.deskew(comp_clean, trace_prob(comp_clean))
    assert abs(angle) < 0.08


def test_deskew_small_tilt_is_precise(comp_clean):
    img = rotate(comp_clean, 0.6)
    _, _, angle = geometry.deskew(img, trace_prob(img))
    assert abs(angle - 0.6) < 0.08


def test_column_mm_follows_uneven_paper_stretch(comp_clean):
    from conftest import squeeze_right, squeeze_src_x
    px = geometry.estimate_px_per_mm(comp_clean)
    img = squeeze_right(comp_clean, (255, 255, 255))
    h, w = img.shape[:2]
    mm = geometry.column_mm(img, (int(0.3 * h), int(0.9 * h)), px)
    assert mm.shape == (w,)
    assert np.all(np.diff(mm) > 0)
    pairs = [(0.15, 0.45), (0.45, 0.68), (0.72, 0.9), (0.3, 0.88)]
    for a, b in pairs:
        xa, xb = int(a * w), int(b * w)
        want = (squeeze_src_x(xb, w) - squeeze_src_x(xa, w)) / px
        assert abs((mm[xb] - mm[xa]) - want) < 0.25, (a, b, mm[xb] - mm[xa], want)


def test_column_mm_is_linear_on_clean_page(comp_clean):
    px = geometry.estimate_px_per_mm(comp_clean)
    h, w = comp_clean.shape[:2]
    mm = geometry.column_mm(comp_clean, (int(0.3 * h), int(0.9 * h)), px)
    x = np.arange(w)
    assert np.abs(np.diff(mm[int(0.1 * w):int(0.9 * w)]) - 1 / px).max() < 0.02
    assert abs((mm[int(0.9 * w)] - mm[int(0.1 * w)]) - 0.8 * w / px) < 0.2


def test_paper_region_finds_the_page_on_a_busy_background(comp_clean):
    from conftest import on_background
    img, region, _ = on_background(comp_clean)
    got = geometry.paper_region(img)
    assert got.shape == region.shape
    inter = np.logical_and(got > 0, region > 0).sum()
    union = np.logical_or(got > 0, region > 0).sum()
    assert inter / union > 0.95


def test_paper_region_keeps_a_full_page_scan(comp_clean):
    got = geometry.paper_region(comp_clean)
    assert (got > 0).mean() > 0.97


def test_grid_scale_harmonic_is_resolved_by_the_strip():
    # moire on a screen photo can make the grid look twice as coarse
    assert abs(geometry.resolve_scale(12.6, 6.4) - 6.3) < 0.01
    assert abs(geometry.resolve_scale(3.2, 6.4) - 6.4) < 0.01
    assert geometry.resolve_scale(7.52, 7.48) == 7.52      # agreement: keep the grid
    assert geometry.resolve_scale(6.65, 9.86) == 6.65      # strip polluted, not a harmonic: keep the grid


def _bands(h, centres, half=8):
    m = np.zeros((h, 400), np.float32)
    for c in centres:
        m[c - 2:c + 2, :] = 1.0
    return m


def test_find_layout_keeps_an_evenly_spaced_rhythm_strip():
    rows = geometry.find_layout(_bands(1200, [300, 520, 740, 960]))
    assert np.allclose([(a + b) / 2 for a, b in rows], [300, 520, 740, 960], atol=3)


def test_find_layout_ignores_a_header_line_above_three_rows():
    # a 3x4 printout with a strong text line near the top: not a rhythm strip
    m = _bands(1000, [150, 500, 720, 940])
    rows = geometry.find_layout(m)
    assert len(rows) == 3
    assert all(a < c < b for (a, b), c in zip(rows, [500, 720, 940]))
    assert rows[0][0] > 150 + 20                  # the header line is in no band


def test_find_layout_finds_three_rows_without_a_strip():
    assert len(geometry.find_layout(_bands(800, [200, 420, 640]))) == 3


def test_find_layout_gives_up_on_an_empty_mask():
    assert geometry.find_layout(np.zeros((500, 400), np.float32)) == []


def test_grid_scale_locked_on_three_or_four_times_is_resolved_by_the_strip():
    # low-resolution web images: the grid period can lock onto 3 or 4 small squares
    assert abs(geometry.resolve_scale(11.22, 3.83) - 11.22 / 3) < 0.01
    assert abs(geometry.resolve_scale(15.2, 3.9) - 3.8) < 0.01
    assert abs(geometry.resolve_scale(2.5, 7.4) - 7.5) < 0.01


def test_signal_x_range_skips_a_calibration_pulse_at_the_right_end():
    px = 7.5
    m = np.zeros((300, 1200), np.float32)
    m[200:203, 100:1000] = 1                        # baseline trace, then the pulse at the right end
    m[125:203, 1006:1009] = 1                       # up 10 mm
    m[125:128, 1006:1044] = 1                       # 5 mm wide
    m[125:203, 1041:1044] = 1                       # down
    x0, x1 = geometry.signal_x_range(m, (100, 300), px)
    assert abs(x0 - 100) <= 2
    assert abs(x1 - 1000) <= 8
