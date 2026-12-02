from pathlib import Path

import numpy as np
import pytest

from ecgimg.leads import LEADS, panel_time_window
from ecgimg.submission import load_truth, to_rows

FIX = Path(__file__).resolve().parent.parent / "data" / "fixtures" / "comp" / "train"


def _signals(fs, nan=False):
    sig = {l: np.sin(np.linspace(0, 20, int(fs * 2.5))) for l in LEADS}
    sig["II"] = np.sin(np.linspace(0, 80, int(fs * 10)))
    if nan:
        sig["V3"][5:9] = np.nan
    return sig


def test_to_rows_lengths_and_ids():
    df = to_rows("62", _signals(500), fs=500)
    counts = df["id"].str.split("_").str[2].value_counts()
    assert counts["II"] == 5000
    assert all(counts[l] == 1250 for l in LEADS if l != "II")
    assert df["id"].iloc[0].startswith("62_0_")
    assert "62_0_I" in set(df["id"])


def test_to_rows_never_emits_nan():
    df = to_rows("62", _signals(500, nan=True), fs=500)
    assert np.isfinite(df["value"]).all()


def test_to_rows_fixes_wrong_length():
    sig = _signals(500)
    sig["I"] = sig["I"][:1000]
    sig["V1"] = np.concatenate([sig["V1"], sig["V1"]])
    df = to_rows("7", sig, fs=500)
    counts = df["id"].str.split("_").str[2].value_counts()
    assert counts["I"] == 1250 and counts["V1"] == 1250


def test_to_rows_fractional_fs_uses_floor():
    df = to_rows("9", _signals(250.5), fs=250.5)
    counts = df["id"].str.split("_").str[2].value_counts()
    assert counts["II"] == 2505 and counts["I"] == 626


def test_panel_time_window():
    assert panel_time_window("II") == (0.0, 10.0)
    assert panel_time_window("I") == (0.0, 2.5)
    assert panel_time_window("aVF") == (2.5, 5.0)
    assert panel_time_window("V3") == (5.0, 7.5)
    assert panel_time_window("V6") == (7.5, 10.0)


def test_load_truth_crops_to_printed_windows():
    rec = "7663343"
    if not (FIX / rec / f"{rec}.csv").exists():
        pytest.skip("run scripts/fetch_fixtures.py first")
    t = load_truth(FIX / rec / f"{rec}.csv", fs=500)
    assert len(t["II"]) == 5000 and len(t["V4"]) == 1250
    assert all(np.isfinite(v).all() for v in t.values())
