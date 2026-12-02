# Kaggle job (GPU, internet OFF): digitize every test image with the U-Net pipeline -> submission.parquet
import glob as _g, os as _o, shutil as _sh, sys as _s  # Kaggle unpacks the ecgimg-code dataset flat: rebuild the package
_src = _g.glob("/kaggle/input/datasets/*/ecgimg-code/leads.py") + _g.glob("/kaggle/input/ecgimg-code/leads.py")
assert _src, "ecgimg-code dataset not attached"
_sh.rmtree("/kaggle/temp/pkg/ecgimg", ignore_errors=True)
_sh.copytree(_o.path.dirname(_src[0]), "/kaggle/temp/pkg/ecgimg")
_s.path.insert(0, "/kaggle/temp/pkg")

from pathlib import Path

import torch

from ecgimg.model import load, predict_prob
from ecgimg.submission import make_submission

COMP = Path("/kaggle/input/competitions/physionet-ecg-image-digitization")


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = load(_g.glob("/kaggle/input/**/trace_unet.pt", recursive=True)[0], dev)
    sub = make_submission(COMP / "test.csv", COMP / "test",
                          lambda im: predict_prob(net, im, tile=1024, overlap=128, device=dev))
    sub.to_parquet("/kaggle/working/submission.parquet", index=False)
    print(sub.head(), len(sub))
