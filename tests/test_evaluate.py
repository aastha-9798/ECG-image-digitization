import numpy as np
import pandas as pd

from ecgimg.evaluate import VARIANTS, pick_eval_records, summarise


def test_summarise_uses_linear_mean():
    df = pd.DataFrame({"record": ["a", "b"], "variant": ["0003", "0003"], "variant_name": ["colour scan"] * 2,
                       "snr_db": [10.0, 20.0], "seconds": [1.0, 1.0]})
    s = summarise(df)
    row = s[s.variant == "0003"].iloc[0]
    assert np.isclose(row.snr_db_competition, 10 * np.log10((10 + 100) / 2))
    assert np.isclose(row.snr_db_median, 15.0)
    assert row.n == 2
    assert "ALL" in set(s.variant)


def test_pick_eval_records_deterministic_and_excludes():
    tr = pd.DataFrame({"id": range(1000, 1100), "fs": 500})
    a = pick_eval_records(tr, exclude={"1000", "1001"}, n=20, seed=0)
    b = pick_eval_records(tr, exclude={"1000", "1001"}, n=20, seed=0)
    assert a == b and len(a) == 20 and not {"1000", "1001"} & set(a)


def test_variants_cover_competition_types():
    assert set(VARIANTS) == {"0001", "0003", "0004", "0005", "0006", "0009", "0010", "0011", "0012"}
