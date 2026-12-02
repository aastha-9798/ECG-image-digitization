"""U-Net with a ResNet-34 encoder that predicts, per pixel, the probability of being ECG trace."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _conv(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class _Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = _conv(cin + cskip, cout)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class TraceUNet(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet34(weights=weights)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)          # /2, 64
        self.pool = r.maxpool                                       # /4
        self.enc1, self.enc2, self.enc3, self.enc4 = r.layer1, r.layer2, r.layer3, r.layer4  # /4 64, /8 128, /16 256, /32 512
        self.up4 = _Up(512, 256, 256)
        self.up3 = _Up(256, 128, 128)
        self.up2 = _Up(128, 64, 64)
        self.up1 = _Up(64, 64, 32)
        self.full = _conv(32 + 3, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        s0 = self.stem(x)
        e1 = self.enc1(self.pool(s0))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        d = self.up4(e4, e3)
        d = self.up3(d, e2)
        d = self.up2(d, e1)
        d = self.up1(d, s0)
        d = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.full(torch.cat([d, x], dim=1)))


def to_tensor(images: list[np.ndarray]) -> torch.Tensor:
    """BGR uint8 HxWx3 images -> normalised float tensor N x 3 x H x W (RGB)."""
    x = torch.from_numpy(np.stack(images)[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN) / STD


def load(path: str, device: str = "cpu") -> TraceUNet:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    net = TraceUNet(pretrained=False)
    net.load_state_dict(ckpt["state_dict"] if "state_dict" in ckpt else ckpt)
    return net.to(device).eval()


@torch.no_grad()
def predict_prob(net: TraceUNet, image: np.ndarray, tile: int = 1024, overlap: int = 128,
                 device: str = "cpu") -> np.ndarray:
    """Trace probability for a whole BGR image, predicted in overlapping tiles (keeps memory bounded)."""
    h, w = image.shape[:2]
    ph, pw = (-h) % 32, (-w) % 32
    img = np.pad(image, ((0, ph), (0, pw), (0, 0)), mode="edge")
    H, W = img.shape[:2]
    tile = min(tile, max(H, W))
    tile -= tile % 32
    th, tw = min(tile, H), min(tile, W)
    out = np.zeros((H, W), np.float32)
    step_y, step_x = max(32, th - overlap), max(32, tw - overlap)
    ys = list(range(0, max(1, H - th + 1), step_y))
    xs = list(range(0, max(1, W - tw + 1), step_x))
    if ys[-1] != H - th:
        ys.append(H - th)
    if xs[-1] != W - tw:
        xs.append(W - tw)
    m = overlap // 2
    net = net.to(device).eval()
    for y in ys:
        for x in xs:
            patch = to_tensor([img[y:y + th, x:x + tw]]).to(device)
            p = torch.sigmoid(net(patch))[0, 0].float().cpu().numpy()
            y0 = 0 if y == 0 else m
            x0 = 0 if x == 0 else m
            out[y + y0:y + th, x + x0:x + tw] = p[y0:, x0:]
    return out[:h, :w]
