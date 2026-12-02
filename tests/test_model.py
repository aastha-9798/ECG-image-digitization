import numpy as np
import torch

from ecgimg.model import TraceUNet, predict_prob
from ecgimg.train import dice_bce_loss, make_batch


def test_unet_output_shape():
    net = TraceUNet(pretrained=False).eval()
    with torch.no_grad():
        y = net(torch.zeros(1, 3, 512, 512))
    assert y.shape == (1, 1, 512, 512)


def test_predict_prob_tiles_match_full():
    torch.manual_seed(0)
    net = TraceUNet(pretrained=False).eval()
    img = (np.random.default_rng(0).random((600, 900, 3)) * 255).astype(np.uint8)
    full = predict_prob(net, img, tile=2048, overlap=0, device="cpu")
    tiled = predict_prob(net, img, tile=256, overlap=96, device="cpu")
    assert full.shape == (600, 900) and tiled.shape == (600, 900)
    assert 0 <= full.min() and full.max() <= 1
    inner = (slice(100, 500), slice(100, 800))
    assert np.abs(full[inner] - tiled[inner]).mean() < 0.02


def test_train_steps_reduce_loss():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    imgs, masks = [], []
    for _ in range(8):
        img = np.full((128, 128, 3), 255, np.uint8)
        m = np.zeros((128, 128), np.uint8)
        y = int(rng.integers(20, 108))
        img[y - 1:y + 2] = 0
        m[y - 1:y + 2] = 255
        imgs.append(img)
        masks.append(m)
    x, t = make_batch(imgs, masks)
    net = TraceUNet(pretrained=False)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    losses = []
    for _ in range(6):
        opt.zero_grad()
        loss = dice_bce_loss(net(x), t)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
