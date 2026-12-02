"""Training loop for the trace U-Net (runs on a Kaggle GPU; the helpers are unit-tested locally)."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ecgimg.augment import augment, random_crop
from ecgimg.model import TraceUNet, to_tensor


def make_batch(images: list[np.ndarray], masks: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    x = to_tensor(images)
    t = torch.from_numpy(np.stack(masks) > 127).float().unsqueeze(1)
    return x, t


def dice_bce_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=torch.tensor(5.0, device=logits.device))
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1)
    return bce + dice.mean()


def dice_score(prob: np.ndarray, mask: np.ndarray, thr: float = 0.5) -> float:
    p, t = prob > thr, mask > 127
    return float(2 * (p & t).sum() / (p.sum() + t.sum() + 1e-9))


def fit_max_side(img: np.ndarray, mask: np.ndarray, max_side: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Shrink a render to the size the digitizer works at (it resizes inputs to MAX_SIDE)."""
    h, w = mask.shape
    s = 1.0 if not max_side else min(1.0, max_side / max(h, w))
    if s >= 1.0:
        return img, mask
    size = (int(w * s), int(h * s))
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
    return img, np.where(mask > 64, 255, 0).astype(np.uint8)


class RenderDataset(torch.utils.data.Dataset):
    def __init__(self, root: Path, split: str, crop: int, n_images: int | None, seed: int, augment_on: bool,
                 max_side: int | None = None):
        self.max_side = max_side
        self.imgs = sorted((root / "images" / split).glob("*.*"))[:n_images]
        self.root, self.split, self.crop, self.seed, self.aug = root, split, crop, seed, augment_on
        self.epoch = 0

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, self.epoch, i))
        img = cv2.imread(str(self.imgs[i]), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(self.root / "masks" / self.split / (self.imgs[i].stem + ".png")), cv2.IMREAD_GRAYSCALE)
        img, mask = fit_max_side(img, mask, self.max_side)
        if self.aug:
            img, mask = augment(img, mask, rng)
        img, mask = random_crop(img, mask, self.crop, rng)
        x, t = make_batch([img], [mask])
        return x[0], t[0]


@dataclass
class TrainConfig:
    data_root: str
    out_dir: str = "/kaggle/working"
    crop: int = 512
    batch_size: int = 16
    lr: float = 3e-4
    epochs: int = 15
    n_images: int | None = None
    workers: int = 4
    seed: int = 0
    time_limit_h: float = 8.0
    max_side: int | None = None    # shrink renders to this (the digitizer's MAX_SIDE)
    init_from: str | None = None   # fine-tune from this checkpoint instead of ImageNet weights


def main(cfg: TrainConfig) -> dict:
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    root, out = Path(cfg.data_root), Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tr = RenderDataset(root, "train", cfg.crop, cfg.n_images, cfg.seed, augment_on=True, max_side=cfg.max_side)
    va = RenderDataset(root, "val", cfg.crop, None if cfg.n_images is None else max(8, cfg.n_images // 10),
                       cfg.seed + 1, augment_on=True, max_side=cfg.max_side)
    dl = torch.utils.data.DataLoader(tr, cfg.batch_size, shuffle=True, num_workers=cfg.workers, drop_last=True,
                                     persistent_workers=False)
    net = TraceUNet(pretrained=cfg.init_from is None)
    if cfg.init_from:
        ck = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * len(dl))
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    best, history = -1.0, []
    for ep in range(cfg.epochs):
        tr.epoch = ep
        net.train()
        losses = []
        for x, t in dl:
            x, t = x.to(dev), t.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev, enabled=dev == "cuda"):
                loss = dice_bce_loss(net(x), t)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        net.eval()
        dices = []
        with torch.no_grad():
            for i in range(len(va)):
                x, t = va[i]
                p = torch.sigmoid(net(x[None].to(dev)))[0, 0].float().cpu().numpy()
                dices.append(dice_score(p, t[0].numpy() * 255))
        row = dict(epoch=ep, loss=float(np.mean(losses)), val_dice=float(np.mean(dices)),
                   minutes=round((time.time() - t0) / 60, 1))
        history.append(row)
        print(json.dumps(row), flush=True)
        if row["val_dice"] > best:
            best = row["val_dice"]
            torch.save({"state_dict": net.state_dict(), "cfg": asdict(cfg), "epoch": ep, "val_dice": best},
                       out / "trace_unet.pt")
        (out / "history.json").write_text(json.dumps(history, indent=1))
        if (time.time() - t0) / 3600 > cfg.time_limit_h:
            print("time limit reached; stopping", flush=True)
            break
    return {"best_val_dice": best, "history": history}
