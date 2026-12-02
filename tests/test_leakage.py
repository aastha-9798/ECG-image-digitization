import numpy as np
from scipy.signal import resample

from ecgimg.leakage import fingerprint, match


def _ecg(seed, fs, sec=10):
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * sec)) / fs
    hr = rng.uniform(0.9, 1.6)
    return np.sin(2 * np.pi * hr * t) ** 15 + 0.2 * np.sin(2 * np.pi * rng.uniform(0.2, 0.4) * t) + 0.05 * rng.normal(size=t.size)


def test_same_signal_matches_across_sampling_rates():
    a = _ecg(1, 500)
    b = resample(a, 1000)  # same record at 100 Hz
    fa, fb = fingerprint(a, 500), fingerprint(b, 100)
    assert fa.shape == (1000,) and fb.shape == (1000,)
    m = match(fa[None], fb[None], thresh=0.98)
    assert len(m) == 1 and m[0][:2] == (0, 0) and m[0][2] > 0.99


def test_unrelated_signals_do_not_match():
    fa = np.stack([fingerprint(_ecg(s, 500), 500) for s in range(5)])
    fb = np.stack([fingerprint(np.random.default_rng(100 + s).normal(size=5000), 500) for s in range(5)])
    assert match(fa, fb, thresh=0.98) == []
