"""Stage-by-stage diagnosis of the U-Net digitizer on local real-image fixtures.

For each image: geometry numbers (tilt, grid ruler, strip ruler, rows, strip ends), per-lead SNR,
and two "what if" checks per lead: best amplitude gain and best time stretch. A gain far from 1
means the vertical scale is wrong; a stretch far from 1 (or a big SNR jump) means the time axis is.
Writes outputs/diag/diag.csv and an overlay picture per image.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecgimg import digitize as D, geometry  # noqa: E402
from ecgimg.leads import LEADS  # noqa: E402
from ecgimg.metric import align_signals  # noqa: E402
from ecgimg.submission import load_truth  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
COMP = ROOT / "data" / "fixtures" / "comp" / "train"
OUT = ROOT / "outputs" / "diag"


def snr_db(t, p, fs):
    a = align_signals(t.copy(), p.copy(), int(fs * 0.2))
    a = np.nan_to_num(a)  # the metric counts shifted-out samples as 0
    noise = np.sum((t - a) ** 2)
    return 10 * np.log10(np.sum(t ** 2) / max(noise, 1e-12)), a


def probe(t, p, fs):
    base, a = snr_db(t, p, fs)
    g = float(np.dot(t - t.mean(), a - a.mean()) / max(np.dot(a - a.mean(), a - a.mean()), 1e-12))
    best_s, best_v = 1.0, base
    n = len(p)
    for s in np.arange(0.97, 1.0301, 0.01):
        q = np.interp(np.arange(n) / s, np.arange(n), p)
        v, _ = snr_db(t, q, fs)
        if v > best_v:
            best_s, best_v = float(s), v
    gv, _ = snr_db(t, p * g, fs) if 0.2 < g < 5 else (base, None)
    return base, g, gv, best_s, best_v


def main():
    from ecgimg.model import load, predict_prob
    net = load(str(ROOT / "models" / "trace_unet.pt"))
    fs_by = pd.read_csv(ROOT / "data" / "fixtures" / "comp" / "train.csv").set_index("id")["fs"].to_dict()
    OUT.mkdir(parents=True, exist_ok=True)
    rows_out = []
    for rec_dir in sorted(COMP.iterdir()):
        rec = rec_dir.name
        fs = float(fs_by[int(rec)])
        truth = load_truth(rec_dir / f"{rec}.csv", fs)
        for img_path in sorted(rec_dir.glob("*.png")):
            var = img_path.stem.split("-")[1]
            image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            h, w = image.shape[:2]
            s = min(1.0, D.MAX_SIDE / max(h, w))
            if s < 1:
                image = cv2.resize(image, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            cache = OUT / f"{img_path.stem}_prob.npy"
            if cache.exists():
                prob = np.load(cache)
            else:
                prob = predict_prob(net, image).astype(np.float32)
                np.save(cache, prob)
            img2, prob2, angle = geometry.deskew(image, prob)
            px_grid = geometry.estimate_px_per_mm(img2)
            rows = geometry.find_rows(prob2)
            info = dict(record=rec, variant=var, w=image.shape[1], angle=round(angle, 2),
                        px_grid=round(px_grid, 3), n_rows=len(rows))
            if len(rows) == 4:
                x0, x1 = geometry.signal_x_range(prob2, rows[3], px_grid)
                info.update(px_strip=round((x1 - x0) / geometry.RHYTHM_MM, 3), x0=x0, x1=x1)
            sig = D.digitize(image, lambda im: prob, fs)
            for lead in LEADS:
                base, g, gv, st, sv = probe(truth[lead], sig[lead], fs)
                rows_out.append({**info, "lead": lead, "snr": base, "gain": g, "snr_gain": gv,
                                 "stretch": st, "snr_stretch": sv})
            # overlay picture
            ov = img2.copy()
            ov[prob2 > 0.5] = (235, 99, 37)
            for top, bot in rows:
                cv2.line(ov, (0, top), (ov.shape[1], top), (0, 200, 0), 2)
            if "x0" in info:
                for x in (info["x0"], info["x1"]):
                    cv2.line(ov, (x, 0), (x, ov.shape[0]), (0, 0, 255), 2)
            cv2.imwrite(str(OUT / f"{img_path.stem}_overlay.jpg"), cv2.resize(ov, None, fx=0.5, fy=0.5))
            print(info, flush=True)
    df = pd.DataFrame(rows_out)
    df.to_csv(OUT / "diag.csv", index=False)
    print(df.groupby(["variant", "record"])[["snr", "gain", "snr_gain", "stretch", "snr_stretch"]]
          .median().round(2).to_string())


if __name__ == "__main__":
    main()
