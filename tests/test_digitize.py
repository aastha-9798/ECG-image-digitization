import numpy as np

from conftest import rotate
from ecgimg.classical import trace_prob
from ecgimg.digitize import digitize
from ecgimg.leads import LEADS, n_samples
from ecgimg.metric import record_snr_db


def _valid(sig, fs):
    assert set(sig) == set(LEADS)
    for lead, x in sig.items():
        assert len(x) == n_samples(lead, fs), lead
        assert np.isfinite(x).all(), lead


def test_digitize_classical_on_clean_render(comp_clean, comp_truth):
    sig = digitize(comp_clean, trace_prob, fs=500)
    _valid(sig, 500)
    assert record_snr_db(comp_truth, sig, fs=500) >= 8


def test_digitize_rotated_7deg_returns_valid_output(comp_clean, comp_truth):
    sig = digitize(rotate(comp_clean, 7.0), trace_prob, fs=500)
    _valid(sig, 500)
    assert record_snr_db(comp_truth, sig, fs=500) >= 5


def test_output_lengths_follow_fs(comp_clean):
    for fs in (100, 250, 500, 1000):
        _valid(digitize(comp_clean, trace_prob, fs=fs), fs)


def test_empty_mask_gives_zero_leads_no_nan(comp_clean):
    sig = digitize(comp_clean, lambda im: np.zeros(im.shape[:2], np.float32), fs=500)
    _valid(sig, 500)
    assert all(np.abs(x).max() == 0 for x in sig.values())


def test_garbage_image_does_not_crash():
    img = (np.random.default_rng(0).random((900, 1200, 3)) * 255).astype(np.uint8)
    _valid(digitize(img, trace_prob, fs=500), 500)


SYNTH_IDS = sorted({p.name.split("_")[0] for p in __import__("conftest").SYNTH.glob("*_img.png")})


def _synth(eid):
    import cv2
    from conftest import SYNTH
    from ecgimg.leads import panel_time_window
    img = cv2.imread(str(SYNTH / f"{eid}_img.png"))
    mask = cv2.imread(str(SYNTH / f"{eid}_mask.png"), cv2.IMREAD_GRAYSCALE)
    z = np.load(SYNTH / f"{eid}_sig.npz")
    fs = float(z["fs"])
    names = [str(n).upper() for n in z["leads"]]
    truth = {}
    for lead in LEADS:
        x = z["signal"][:, names.index(lead.upper())].astype(float)
        a, b = panel_time_window(lead)
        truth[lead] = x[int(a * fs): int(a * fs) + n_samples(lead, fs)]
    def prob_fn(im):
        return cv2.resize(mask, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return img, prob_fn, truth, fs


import pytest  # noqa: E402


@pytest.mark.parametrize("eid", SYNTH_IDS)
def test_digitize_with_true_mask_snr(eid):
    img, prob_fn, truth, fs = _synth(eid)
    assert record_snr_db(truth, digitize(img, prob_fn, fs), fs) >= 13.5  # see ledger ruling (Task 5)


@pytest.mark.parametrize("eid", SYNTH_IDS[:1])
def test_digitize_true_mask_rotated_7deg(eid):
    import cv2
    img, prob_fn, truth, fs = _synth(eid)
    mask = (prob_fn(img) * 255).astype(np.uint8)
    rimg, rmask = rotate(img, 7.0), rotate(mask, 7.0, border=0)
    sig = digitize(rimg, lambda im: cv2.resize(rmask, (im.shape[1], im.shape[0])).astype(np.float32) / 255, fs)
    _valid(sig, fs)
    assert record_snr_db(truth, sig, fs) >= 5


@pytest.mark.parametrize("eid", SYNTH_IDS[:2])
def test_digitize_true_mask_uneven_stretch(eid):
    import cv2
    from conftest import squeeze_right
    img, prob_fn, truth, fs = _synth(eid)
    mask = (prob_fn(img) * 255).astype(np.uint8)
    simg, smask = squeeze_right(img, (255, 255, 255)), squeeze_right(mask, 0)
    sig = digitize(simg, lambda im: cv2.resize(smask, (im.shape[1], im.shape[0])).astype(np.float32) / 255, fs)
    _valid(sig, fs)
    assert record_snr_db(truth, sig, fs) >= 12.5


@pytest.mark.parametrize("eid", SYNTH_IDS[:1])
def test_digitize_page_photographed_on_busy_background(eid):
    import cv2
    from conftest import on_background
    img, prob_fn, truth, fs = _synth(eid)
    mask = (prob_fn(img) * 255).astype(np.uint8)
    pimg, region, pmask = on_background(img, mask)
    # the trace model also fires on the dark cloth pattern outside the page
    bg_dark = ((cv2.cvtColor(pimg, cv2.COLOR_BGR2GRAY) < 80) & (region == 0)).astype(np.uint8) * 255
    fake = np.maximum(pmask, bg_dark)
    sig = digitize(pimg, lambda im: cv2.resize(fake, (im.shape[1], im.shape[0])).astype(np.float32) / 255, fs)
    _valid(sig, fs)
    assert record_snr_db(truth, sig, fs) >= 10


# ---- pages without a rhythm strip, and honest failure reports ----
from ecgimg.digitize import digitize_report  # noqa: E402
from ecgimg.metric import align_signals  # noqa: E402


def _no_strip(page):
    """The same page with the 10 s rhythm strip cut off: a plain 3x4 printout."""
    from ecgimg import geometry
    rows = geometry.find_rows(trace_prob(page))
    return page[:rows[3][0] + 5]


def _mean_snr_db(truth, sig, leads, fs):
    lin = []
    for lead in leads:
        t = np.asarray(truth[lead], float)
        a = np.nan_to_num(align_signals(t.copy(), np.asarray(sig[lead], float)[:len(t)].copy(), int(fs * 0.2)))
        lin.append(np.sum(t ** 2) / max(np.sum((t - a) ** 2), 1e-12))
    return 10 * np.log10(np.mean(lin))


def test_page_without_rhythm_strip_is_digitized(comp_clean, comp_truth):
    fs = 500
    sig, rep = digitize_report(_no_strip(comp_clean), trace_prob, fs)
    _valid(sig, fs)
    assert rep["ok"] and rep["layout"] == "3x4"
    others = [l for l in LEADS if l != "II"]
    assert _mean_snr_db(comp_truth, sig, others, fs) >= 6
    ii = {"II": comp_truth["II"][: int(2.5 * fs)]}       # lead II only has its 2.5 s panel here
    assert _mean_snr_db(ii, sig, ["II"], fs) >= 3
    assert rep["seconds"]["II"] == 2.5


def test_full_page_report(comp_clean):
    sig, rep = digitize_report(comp_clean, trace_prob, 500)
    assert rep["ok"] and rep["layout"] == "3x4 + rhythm strip"
    assert rep["flat"] == [] and rep["seconds"]["II"] == 10.0


def test_report_explains_failure(comp_clean):
    sig, rep = digitize_report(comp_clean, lambda im: np.zeros(im.shape[:2], np.float32), 500)
    _valid(sig, 500)
    assert not rep["ok"]
    assert "row" in rep["message"]
    assert sorted(rep["flat"]) == sorted(LEADS)
