# Kaggle job: score one digitizer method on real competition train images, per image type.
# Generated from kaggle/eval/job_template.py by scripts/make_eval_jobs.py — edit the template, not the copy.
METHOD = "classical"          # "classical" or "unet"
RECORDS = """1012423188 1015663939 1041099777 106482869 1079294623 1100434086 112870634 1154001412 1191130935 1199125619 1228736690 1289824484 1310031403 136433453 1376451566 1382137960 1385441565 1484649389 1533451101 1626620456 1639217796 1653260624 1900639354 1931150025 1951244635 19585145 1962423499 1998779717 2013781946 2036251685 2080106037 2089312114 216148309 2217920672 2218907628 2236982851 2275252873 2289894144 2331005671 2371149418 2373805479 2378903027 243863200 2446033601 2450911060 2485080710 2524174931 2546276044 2589643977 2690485796 2757222712 2780328047 2794926446 2800037729 2863521350 2984362129 2991598184 3030244479 3042142152 3056263433 3102676225 3216270178 3237068156 3240145691 3275080079 3300240206 3309333212 3319357377 3326415034 3337580882 3423415730 3444273312 3451522192 3461422108 3504183759 3591987991 3615951423 3626416640 3637404650 3682562936 3685242994 3765046489 3775310332 3808911155 3816225489 3836654276 3848961967 3893533239 3925211815 3930904435 3975992495 3998442397 4049828212 405307743 4065865612 4073136313 408176954 4106485526 4110346522 4127428244 4158447123 4204675127 4211091537 4241274306 4274554399 435995450 463829555 505886807 514629128 606637005 610253198 627298238 668648821 705134315 735384893 752641433 783542896 821230000 857456286 932446820""".split()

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
