# Kaggle job (GPU): fine-tune the trained U-Net (ecg-train output) with photo-style augmentation:
# the sheet on wood / cloth / desk-clutter backgrounds, renders shrunk to the digitizer's 2500 px.
# Output: trace_unet.pt (best val Dice), history.json, dice_compare.json
EPOCHS = 5
N_IMAGES = None
LR = 1e-4

import glob as _g, os as _o, shutil as _sh, sys as _s  # Kaggle unpacks the ecgimg-code dataset flat: rebuild the package
_src = _g.glob("/kaggle/input/datasets/*/ecgimg-code/leads.py") + _g.glob("/kaggle/input/ecgimg-code/leads.py")
assert _src, "ecgimg-code dataset not attached"
_sh.rmtree("/kaggle/temp/pkg/ecgimg", ignore_errors=True)
_sh.copytree(_o.path.dirname(_src[0]), "/kaggle/temp/pkg/ecgimg")
_s.path.insert(0, "/kaggle/temp/pkg")

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from ecgimg.classical import trace_prob
from ecgimg.model import predict_prob
from ecgimg.train import TrainConfig, dice_score, main

init = _g.glob("/kaggle/input/**/trace_unet.pt", recursive=True)
assert init, "ecg-train output not attached"
print("init:", init[0], flush=True)
roots = [Path(p).parent.parent for p in _g.glob("/kaggle/input/**/images/train", recursive=True)]
assert roots, "render output not attached"
root = roots[0]
print("data:", root, "train images:", len(list((root / "images" / "train").glob("*"))), flush=True)

cfg = TrainConfig(data_root=str(root), epochs=EPOCHS, n_images=N_IMAGES, workers=4, time_limit_h=5.0, lr=LR,
                  max_side=2500, init_from=init[0])
res = main(cfg)

# Dice of the learned mask vs the classical colour rule on the same (un-augmented) validation renders
net = torch.load("/kaggle/working/trace_unet.pt", map_location="cpu", weights_only=False)
from ecgimg.model import TraceUNet
m = TraceUNet(pretrained=False)
m.load_state_dict(net["state_dict"])
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = m.to(dev).eval()
d_unet, d_cls = [], []
for p in sorted((root / "images" / "val").glob("*"))[:40]:
    img = cv2.imread(str(p))
    mask = cv2.imread(str(root / "masks" / "val" / (p.stem + ".png")), cv2.IMREAD_GRAYSCALE)
    d_unet.append(dice_score(predict_prob(m, img, device=dev), mask))
    d_cls.append(dice_score(trace_prob(img), mask))
out = {"best_val_dice_augmented": res["best_val_dice"], "clean_val_dice_unet": float(np.mean(d_unet)),
       "clean_val_dice_classical": float(np.mean(d_cls))}
Path("/kaggle/working/dice_compare.json").write_text(json.dumps(out, indent=1))
print(out)
