"""Precompute the U-Net output for the local real test images, so the demo app shows them instantly."""
from __future__ import annotations
import sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecgimg import digitize as D  # noqa: E402
from ecgimg.leads import LEADS  # noqa: E402
from ecgimg.model import load, predict_prob  # noqa: E402
from ecgimg.submission import load_truth  # noqa: E402
from scripts.diagnose import snr_db  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
COMP = ROOT / "data" / "fixtures" / "comp" / "train"
OUT = ROOT / "outputs" / "demo_prob"

def main():
    net = load(str(ROOT / "models" / "trace_unet.pt"))
    fs_by = pd.read_csv(ROOT / "data" / "fixtures" / "comp" / "train.csv").set_index("id")["fs"].to_dict()
    rows = []
    for rec_dir in sorted(COMP.iterdir()):
        rec = rec_dir.name
        fs = float(fs_by[int(rec)])
        truth = load_truth(rec_dir / f"{rec}.csv", fs)
        for p in sorted(rec_dir.glob("*.png")):
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            s = min(1.0, D.MAX_SIDE / max(h, w))
            if s < 1:
                img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            cache = OUT / f"{p.stem}.npy"
            prob = np.load(cache) if cache.exists() else predict_prob(net, img).astype(np.float16)
            OUT.mkdir(parents=True, exist_ok=True)
            np.save(cache, prob)
            sig = D.digitize(img, lambda im: prob.astype(np.float32), fs)
            lin = [10 ** (snr_db(truth[l], sig[l], fs)[0] / 10) for l in LEADS]
            rows.append(dict(stem=p.stem, record=rec, variant=p.stem.split("-")[1], snr=10 * np.log10(np.mean(lin))))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "outputs" / "demo_scores.csv", index=False)

if __name__ == "__main__":
    main()
