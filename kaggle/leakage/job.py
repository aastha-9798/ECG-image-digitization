# Kaggle job: which competition train ECGs are also PTB-XL records? (lead-II fingerprint match)
# Output: leakage_matches.csv (comp_id, ptbxl_ecg_id, corr), leakage_log.txt
import glob
import subprocess
import sys
from pathlib import Path

import glob as _g, os as _o, shutil as _sh, sys as _s  # Kaggle unpacks the ecgimg-code dataset flat: rebuild the package
_src = _g.glob("/kaggle/input/datasets/*/ecgimg-code/leads.py") + _g.glob("/kaggle/input/ecgimg-code/leads.py")
assert _src, "ecgimg-code dataset not attached"
_sh.rmtree("/kaggle/temp/pkg/ecgimg", ignore_errors=True)
_sh.copytree(_o.path.dirname(_src[0]), "/kaggle/temp/pkg/ecgimg")
_s.path.insert(0, "/kaggle/temp/pkg")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "wfdb"], check=False)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import wfdb  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from ecgimg.leakage import fingerprint, match  # noqa: E402

COMP = Path(glob.glob("/kaggle/input/competitions/physionet-ecg-image-digitization/train.csv")[0]).parent
OUT = Path("/kaggle/working")


def ptb_fp(path):
    try:
        r = wfdb.rdrecord(path, channel_names=["II"])
        return fingerprint(r.p_signal[:, 0], r.fs)
    except Exception:
        return np.zeros(1000)


def comp_fp(cid, fs):
    d = pd.read_csv(COMP / "train" / str(cid) / f"{cid}.csv", usecols=["II"])
    return fingerprint(d["II"].to_numpy(), fs)


def main():
    ptb_root = Path(glob.glob("/kaggle/input/datasets/*/*/*/ptbxl_database.csv")[0]).parent
    db = pd.read_csv(ptb_root / "ptbxl_database.csv")
    tr = pd.read_csv(COMP / "train.csv")
    fa = np.stack(Parallel(n_jobs=-1)(delayed(comp_fp)(c, f) for c, f in zip(tr.id, tr.fs)))
    fb = np.stack(Parallel(n_jobs=-1)(delayed(ptb_fp)(str(ptb_root / f)) for f in db.filename_hr))
    m = match(fa, fb, thresh=0.98)
    res = pd.DataFrame([(tr.id.iloc[i], db.ecg_id.iloc[j], c) for i, j, c in m],
                       columns=["comp_id", "ptbxl_ecg_id", "corr"])
    res.to_csv(OUT / "leakage_matches.csv", index=False)
    msg = f"competition train records: {len(tr)}; PTB-XL records: {len(db)}; matches (corr>0.98): {len(res)}"
    print(msg)
    (OUT / "leakage_log.txt").write_text(msg + "\n" + res.describe().to_string())


main()
