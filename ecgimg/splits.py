"""Pick PTB-XL records to render: folds 1-8 train, fold 9 val; fold 10 and excluded ids never used."""
from __future__ import annotations

import pandas as pd


def select_render_records(ptbxl_db: pd.DataFrame, d0_ids: set[int], extra_exclude: set[int],
                          n_train: int, n_val: int, seed: int = 0) -> pd.DataFrame:
    db = ptbxl_db[~ptbxl_db["ecg_id"].isin(set(d0_ids) | set(extra_exclude))]
    train = db[db["strat_fold"].between(1, 8)]
    val = db[db["strat_fold"] == 9]
    train = train.sample(n=min(n_train, len(train)), random_state=seed).assign(split="train")
    val = val.sample(n=min(n_val, len(val)), random_state=seed).assign(split="val")
    return pd.concat([train, val])[["ecg_id", "filename_hr", "split"]].reset_index(drop=True)
