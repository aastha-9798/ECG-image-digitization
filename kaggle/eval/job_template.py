# Kaggle job: score one digitizer method on real competition train images, per image type.
# Generated from kaggle/eval/job_template.py by scripts/make_eval_jobs.py — edit the template, not the copy.
METHOD = "__METHOD__"          # "classical" or "unet"
RECORDS = """__RECORDS__""".split()

import glob as _g, os as _o, shutil as _sh, sys as _s  # Kaggle unpacks the ecgimg-code dataset flat: rebuild the package
_src = _g.glob("/kaggle/input/datasets/*/ecgimg-code/leads.py") + _g.glob("/kaggle/input/ecgimg-code/leads.py")
assert _src, "ecgimg-code dataset not attached"
_sh.rmtree("/kaggle/temp/pkg/ecgimg", ignore_errors=True)
_sh.copytree(_o.path.dirname(_src[0]), "/kaggle/temp/pkg/ecgimg")
_s.path.insert(0, "/kaggle/temp/pkg")

import os
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from ecgimg.evaluate import run, summarise

COMP = Path("/kaggle/input/competitions/physionet-ecg-image-digitization")
OUT = Path("/kaggle/working")
FS = {str(i): float(f) for i, f in pd.read_csv(COMP / "train.csv")[["id", "fs"]].values}


def prob_fn_factory():
    if METHOD == "classical":
        from ecgimg.classical import trace_prob
        return trace_prob
    import torch
    from ecgimg.model import load, predict_prob
    ckpt = (glob_one("/kaggle/input/**/trace_unet.pt"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = load(ckpt, dev)
    return lambda im: predict_prob(net, im, tile=1024, overlap=128, device=dev)


def glob_one(pattern):
    hits = _g.glob(pattern, recursive=True)
    assert hits, pattern
    return hits[0]


def _chunk(recs):
    return run(recs, COMP / "train", FS, prob_fn_factory(), METHOD)


def main():
    if METHOD == "classical":
        n = os.cpu_count()
        with Pool(n) as pool:
            df = pd.concat(pool.map(_chunk, [RECORDS[i::n] for i in range(n)]))
    else:
        df = run(RECORDS, COMP / "train", FS, prob_fn_factory(), METHOD)
    df.to_csv(OUT / f"eval_{METHOD}.csv", index=False)
    s = summarise(df)
    s.to_csv(OUT / f"summary_{METHOD}.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
