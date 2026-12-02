import numpy as np
import pandas as pd

from ecgimg.masks import lead_boxes, trace_mask
from ecgimg.splits import select_render_records


def _config():
    return {"leads": [{
        "lead_name": "I",
        "plotted_pixels": [[50, x] for x in range(10, 91)],  # [y, x] pairs as ECG-Image-Kit stores them (verified in Task 3 step 4)
        "lead_bounding_box": {"0": [40, 5], "1": [40, 95], "2": [60, 95], "3": [60, 5]},
    }]}


def test_trace_mask_draws_polyline():
    m = trace_mask(_config(), height=100, width=120)
    assert m.dtype == np.uint8
    assert m[50, 10:91].min() > 0
    assert m[10].max() == 0
    assert m[:, 100:].max() == 0


def test_trace_mask_respects_image_size():
    assert trace_mask(_config(), height=64, width=200).shape == (64, 200)


def test_lead_boxes():
    assert lead_boxes(_config()) == {"I": (5, 40, 95, 60)}


def test_select_render_records_excludes_d0_and_fold10():
    db = pd.DataFrame({
        "ecg_id": range(1, 101),
        "filename_hr": [f"records500/x/{i:05d}_hr" for i in range(1, 101)],
        "strat_fold": [(i % 10) + 1 for i in range(100)],
    })
    out = select_render_records(db, d0_ids={1, 2, 3}, extra_exclude={9}, n_train=50, n_val=5, seed=0)
    assert not set(out.ecg_id) & {1, 2, 3, 9}
    folds = db.set_index("ecg_id").loc[out.ecg_id, "strat_fold"].to_numpy()
    assert 10 not in folds
    split = out.set_index("ecg_id")["split"]
    assert all((split[e] == "val") == (f == 9) for e, f in zip(out.ecg_id, folds))
    assert (out.split == "val").sum() == 5
    assert (out.split == "train").sum() <= 50
    assert list(out.columns) == ["ecg_id", "filename_hr", "split"]
