# Kaggle job: render PTB-XL ECGs as printout images (ECG-Image-Kit) + exact trace masks.
# Inputs: PTB-XL (khyeh0719/ptb-xl-dataset), ECG-Image-Database (for the D0 exclusion list), ecgimg-code.
# Output (/kaggle/working): images/{split}/{ecg_id}.png, masks/{split}/{ecg_id}.png, configs/{ecg_id}.json,
#                           meta.csv, d0_check.csv, render_log.txt
import glob
import json
import os
import random
import shutil
import subprocess
import sys
import time
import types
from multiprocessing import Pool
from pathlib import Path

N_TRAIN = 4000    # smoke: 20 / full: 4000
N_VAL = 400       # smoke: 5  / full: 400
SHARD = (0, 1)    # (index, count) to split a full run across several Kaggle sessions
SEED = 0

import glob as _g, os as _o, shutil as _sh, sys as _s  # Kaggle unpacks the ecgimg-code dataset flat: rebuild the package
_src = _g.glob("/kaggle/input/datasets/*/ecgimg-code/leads.py") + _g.glob("/kaggle/input/ecgimg-code/leads.py")
assert _src, "ecgimg-code dataset not attached"
_sh.rmtree("/kaggle/temp/pkg/ecgimg", ignore_errors=True)
_sh.copytree(_o.path.dirname(_src[0]), "/kaggle/temp/pkg/ecgimg")
_s.path.insert(0, "/kaggle/temp/pkg")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "wfdb", "qrcode"], check=False)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import wfdb  # noqa: E402

from ecgimg.masks import trace_mask  # noqa: E402
from ecgimg.splits import select_render_records  # noqa: E402

OUT = Path("/kaggle/working")
KIT = Path("/kaggle/temp/ecg-image-kit")
GEN = KIT / "codes" / "ecg-image-generator"
TMP = Path("/kaggle/temp/render_tmp")


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "render_log.txt", "a") as f:
        f.write(msg + "\n")


def find_ptbxl():
    csv = glob.glob("/kaggle/input/datasets/*/*/*/ptbxl_database.csv")
    assert csv, "ptbxl_database.csv not found under /kaggle/input"
    return Path(csv[0]).parent


def d0_ids_and_check(ptb_root, db):
    d0 = sorted(glob.glob("/kaggle/input/datasets/*/ecg-image-database/**/D0_*/D0_*.hea", recursive=True))
    ids = {int(Path(h).stem.split("_")[1]) for h in d0}
    rows = []
    for h in d0[:5]:
        rid = int(Path(h).stem.split("_")[1])
        a = wfdb.rdrecord(h[:-4]).p_signal[:, 1]
        fn = db.loc[db.ecg_id == rid, "filename_hr"]
        if fn.empty:
            rows.append((rid, np.nan))
            continue
        b = wfdb.rdrecord(str(ptb_root / fn.iloc[0])).p_signal[:, 1]
        n = min(len(a), len(b))
        rows.append((rid, float(np.corrcoef(a[:n], b[:n])[0, 1])))
    pd.DataFrame(rows, columns=["d0_id", "corr_with_ptbxl_ecg_id"]).to_csv(OUT / "d0_check.csv", index=False)
    log("D0 records:", len(ids), "check:", rows)
    return ids


def setup_kit():
    if not GEN.exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1",
                        "https://github.com/alphanumericslab/ecg-image-kit", str(KIT)], check=True)
    sys.modules.setdefault("imgaug", types.ModuleType("imgaug"))  # only used by augmentation we don't run
    sys.modules["imgaug"].augmenters = types.ModuleType("augmenters")
    sys.modules.setdefault("imgaug.augmenters", sys.modules["imgaug"].augmenters)
    sys.path.insert(0, str(GEN))
    os.chdir(GEN)


def render_one(row):
    from scipy.stats import bernoulli
    from extract_leads import get_paper_ecg
    from helper_functions import read_config_file

    ecg_id, src, split = int(row["ecg_id"]), row["src"], row["split"]
    rng = random.Random(SEED * 1_000_003 + ecg_id)
    work = TMP / str(ecg_id)
    work.mkdir(parents=True, exist_ok=True)
    try:
        base = Path(src).name  # keep the original name: the .hea file refers to its .dat by name
        for ext in (".hea", ".dat"):
            shutil.copy(src + ext, work / f"{base}{ext}")
        dpi = rng.choice([150, 200, 300])
        colour = rng.choice([1, 2, 5, 5])  # brown, pink, red (most common)
        bw = rng.random() < 0.2
        configs = read_config_file(str(GEN / "config.yaml"))
        out = get_paper_ecg(
            input_file=str(work / f"{base}.dat"), header_file=str(work / f"{base}.hea"),
            output_directory=str(work), seed=ecg_id, add_dc_pulse=bernoulli(1), add_bw=bernoulli(1 if bw else 0),
            show_grid=bernoulli(1), add_print=bernoulli(0.7), configs=configs, start_index=0,
            store_configs=2, store_text_bbox=False, resolution=dpi, pad_inches=0,
            font_type=str(GEN / "Fonts" / rng.choice(os.listdir(GEN / "Fonts"))),
            standard_colours=False if bw else colour, full_mode="II", bbox=True, columns=4,
        )
        png = Path(out[0])
        cfg = json.loads(png.with_suffix(".json").read_text())
        img = cv2.imread(str(png), cv2.IMREAD_COLOR)
        mask = trace_mask(cfg, img.shape[0], img.shape[1], thickness=max(2, round(dpi / 100)))
        for sub in ("images", "masks"):
            (OUT / sub / split).mkdir(parents=True, exist_ok=True)
        (OUT / "configs").mkdir(exist_ok=True)
        cv2.imwrite(str(OUT / "images" / split / f"{ecg_id}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(OUT / "masks" / split / f"{ecg_id}.png"), mask)
        for lead in cfg.get("leads", []):
            lead.pop("plotted_pixels", None)  # already drawn into the mask; keep the JSON small
        (OUT / "configs" / f"{ecg_id}.json").write_text(json.dumps(cfg))
        rec = wfdb.rdrecord(src)
        (OUT / "signals").mkdir(exist_ok=True)
        np.savez_compressed(OUT / "signals" / f"{ecg_id}.npz", signal=rec.p_signal.astype(np.float32),
                            leads=np.array(rec.sig_name), fs=rec.fs)
        return dict(ecg_id=ecg_id, split=split, width=img.shape[1], height=img.shape[0], dpi=dpi,
                    bw=bw, grid_colour="bw" if bw else colour, x_grid=cfg.get("x_grid"), y_grid=cfg.get("y_grid"),
                    px_per_mm=dpi / 25.4, ok=True, error="")
    except Exception as e:  # keep going; failures are listed in meta.csv
        return dict(ecg_id=ecg_id, split=split, ok=False, error=repr(e)[:300])
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    ptb = find_ptbxl()
    db = pd.read_csv(ptb / "ptbxl_database.csv")
    d0 = d0_ids_and_check(ptb, db)
    leak = glob.glob("/kaggle/input/**/leakage_matches.csv", recursive=True)
    extra = set(pd.read_csv(leak[0]).ptbxl_ecg_id) if leak else set()
    log("extra exclusions (competition train records):", len(extra), "overlap with D0:", len(extra & d0))
    sel = select_render_records(db, d0_ids=d0, extra_exclude=extra, n_train=N_TRAIN, n_val=N_VAL, seed=SEED)
    sel = sel.iloc[SHARD[0]::SHARD[1]].copy()
    sel["src"] = [str(ptb / f) for f in sel.filename_hr]
    log("rendering", len(sel), "records; shard", SHARD)
    setup_kit()
    with Pool(os.cpu_count()) as pool:
        rows = pool.map(render_one, sel.to_dict("records"), chunksize=4)
    meta = pd.DataFrame(rows)
    meta.to_csv(OUT / f"meta_{SHARD[0]}.csv", index=False)
    log("ok", int(meta.ok.sum()), "failed", int((~meta.ok).sum()), f"in {time.time() - t0:.0f}s")
    if (~meta.ok).any():
        log(meta.loc[~meta.ok, "error"].value_counts().head(5).to_string())


if __name__ == "__main__":
    main()
