import numpy as np
import pandas as pd

from ecgimg.figures import save_pipeline_example, save_snr_by_type
from ecgimg.leads import LEADS, n_samples


def test_figures_are_written(tmp_path):
    fs = 100
    sig = {l: np.sin(np.arange(n_samples(l, fs)) / 5) for l in LEADS}
    img = np.full((200, 300, 3), 255, np.uint8)
    prob = np.zeros((200, 300), np.float32)
    save_pipeline_example(img, prob, sig, sig, fs, tmp_path / "a.png", "t")
    summ = pd.DataFrame({"variant": ["0003", "0003", "ALL"], "variant_name": ["colour scan"] * 2 + ["all"],
                         "method": ["classical", "unet", "unet"], "snr_db_competition": [-3.0, 9.0, 8.0]})
    save_snr_by_type(summ, tmp_path / "b.png", official=10.0)
    assert (tmp_path / "a.png").stat().st_size > 1000 and (tmp_path / "b.png").stat().st_size > 1000
