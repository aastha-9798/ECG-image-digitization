from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecgimg import metric
from ecgimg.submission import load_truth

FIX = Path(__file__).resolve().parent.parent / "data" / "fixtures" / "comp" / "train"

_IDS = ['343_0_I', '343_1_I', '343_2_I', '343_0_III', '343_1_III', '343_2_III', '343_0_aVR', '343_1_aVR', '343_2_aVR',
        '343_0_aVL', '343_1_aVL', '343_2_aVL', '343_0_aVF', '343_1_aVF', '343_2_aVF', '343_0_V1', '343_1_V1', '343_2_V1',
        '343_0_V2', '343_1_V2', '343_2_V2', '343_0_V3', '343_1_V3', '343_2_V3', '343_0_V4', '343_1_V4', '343_2_V4',
        '343_0_V5', '343_1_V5', '343_2_V5', '343_0_V6', '343_1_V6', '343_2_V6', '343_0_II', '343_1_II', '343_2_II',
        '343_3_II', '343_4_II', '343_5_II', '343_6_II', '343_7_II', '343_8_II', '343_9_II', '343_10_II', '343_11_II']
_VALUES = [0.1, 0.3, 0.4, 0.6, 0.6, 0.4, 0.2, 0.3, 0.4, 0.5, 0.2, 0.7, 0.2, 0.3, 0.4, 0.8, 0.6, 0.7, 0.2, 0.3, -0.1,
           0.5, 0.6, 0.7, 0.2, 0.9, 0.4, 0.5, 0.6, 0.7, 0.1, 0.3, 0.4, 0.6, 0.6, 0.4, 0.2, 0.3, 0.4, 0.5, 0.2, 0.7,
           0.2, 0.3, 0.4]


def _solution(values):
    return pd.DataFrame({"id": _IDS, "fs": [1] * len(_IDS), "value": values})


def test_official_identical_is_60():
    sol = _solution(_VALUES)
    assert round(metric.score(sol, sol.copy(), "id"), 4) == 60.0


def test_official_one_noisy_value():
    sol = _solution(_VALUES)
    sub = sol.copy()
    sub.loc[0, "value"] = 0.9
    assert round(metric.score(sol, sub, "id"), 4) == 13.6291


def test_official_zero_solution_is_floor():
    sol = _solution([0.0] * len(_IDS))
    assert round(metric.score(sol, _solution(_VALUES), "id"), 4) == -384


def test_align_removes_vertical_shift():
    out = metric.align_signals(np.array([0, 1, 2, 1, 0.]), np.array([10, 11, 12, 11, 10.]))
    assert np.allclose(out, [0, 1, 2, 1, 0], equal_nan=True)


def test_align_corrects_time_shift():
    out = metric.align_signals(np.array([0, 0, 1, 2, 1, 0., 0.]), np.array([1, 2, 1, 0, 0, 0, 0.]))
    assert np.allclose(out, [np.nan, np.nan, 1, 2, 1, 0, 0], equal_nan=True)


def _fixture():
    rec = "7663343"
    if not (FIX / rec / f"{rec}.csv").exists():
        pytest.skip("run scripts/fetch_fixtures.py first")
    return load_truth(FIX / rec / f"{rec}.csv", fs=500)


def test_record_snr_perfect_is_60():
    truth = _fixture()
    assert round(metric.record_snr_db(truth, truth, fs=500), 4) == 60.0


def test_record_snr_shift_invariant():
    truth = _fixture()
    pred = {k: v + 0.5 for k, v in truth.items()}
    pred["II"] = np.roll(truth["II"], 50) + 0.5  # 0.1 s at 500 Hz
    assert metric.record_snr_db(truth, pred, fs=500) >= 25
