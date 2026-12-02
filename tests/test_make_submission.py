import shutil

import pandas as pd

from conftest import COMP, ROOT
from ecgimg.classical import trace_prob
from ecgimg.metric import score
from ecgimg.submission import make_submission


def test_make_submission_matches_sample_shape_and_scores(tmp_path):
    test_rows = []
    truth_parts = []
    imgs = tmp_path / "test"
    imgs.mkdir()
    from ecgimg.leads import LEADS, n_samples
    from ecgimg.submission import load_truth, to_rows
    fs_map = pd.read_csv(COMP.parent / "train.csv").set_index("id")["fs"]
    for rec in ["7663343", "10140238"]:
        fs = float(fs_map[int(rec)])
        shutil.copy(COMP / rec / f"{rec}-0001.png", imgs / f"{rec}.png")
        test_rows += [dict(id=int(rec), lead=l, fs=int(fs), number_of_rows=n_samples(l, fs)) for l in LEADS]
        t = to_rows(rec, load_truth(COMP / rec / f"{rec}.csv", fs), fs)
        t["fs"] = fs
        truth_parts.append(t)
    pd.DataFrame(test_rows).to_csv(tmp_path / "test.csv", index=False)
    sub = make_submission(tmp_path / "test.csv", imgs, trace_prob, log=lambda *a: None)
    assert list(sub.columns) == ["id", "value"]
    assert len(sub) == sum(r["number_of_rows"] for r in test_rows)
    assert sub["value"].notna().all()
    solution = pd.concat(truth_parts, ignore_index=True)
    assert score(solution, sub, "id") > 5


def test_make_submission_survives_missing_image(tmp_path):
    (tmp_path / "test").mkdir()
    from ecgimg.leads import LEADS, n_samples
    pd.DataFrame([dict(id=42, lead=l, fs=500, number_of_rows=n_samples(l, 500)) for l in LEADS]).to_csv(
        tmp_path / "test.csv", index=False)
    sub = make_submission(tmp_path / "test.csv", tmp_path / "test", trace_prob, log=lambda *a: None)
    assert len(sub) == 5000 + 11 * 1250 and (sub["value"] == 0).all()
