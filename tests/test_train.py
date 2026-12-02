import cv2
import numpy as np
import torch

from ecgimg.model import TraceUNet
from ecgimg.train import TrainConfig, fit_max_side, main


def _tiny_dataset(root):
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "masks" / split).mkdir(parents=True)
        for i in range(2):
            img = np.full((96, 128, 3), 255, np.uint8)
            mask = np.zeros((96, 128), np.uint8)
            cv2.line(img, (0, 40 + i), (127, 50), (0, 0, 0), 2)
            cv2.line(mask, (0, 40 + i), (127, 50), 255, 2)
            cv2.imwrite(str(root / "images" / split / f"{i}.jpg"), img)
            cv2.imwrite(str(root / "masks" / split / f"{i}.png"), mask)


def test_fine_tune_starts_from_the_given_checkpoint(tmp_path):
    _tiny_dataset(tmp_path / "data")
    net = TraceUNet(pretrained=False)
    with torch.no_grad():
        net.head.bias.fill_(0.123) if hasattr(net, "head") else next(iter(net.parameters())).fill_(0.123)
    ck = tmp_path / "init.pt"
    torch.save({"state_dict": net.state_dict()}, ck)
    cfg = TrainConfig(data_root=str(tmp_path / "data"), out_dir=str(tmp_path / "out"), crop=64, batch_size=1,
                      lr=1e-12, epochs=1, workers=0, init_from=str(ck))
    main(cfg)
    got = torch.load(tmp_path / "out" / "trace_unet.pt", weights_only=False)["state_dict"]
    want = dict(net.named_parameters())          # learned weights (batch-norm statistics always move)
    assert all(torch.allclose(got[k].float(), want[k].detach().float(), atol=1e-5) for k in want)


def test_fit_max_side_shrinks_and_keeps_thin_lines():
    img = np.full((1000, 3000, 3), 255, np.uint8)
    mask = np.zeros((1000, 3000), np.uint8)
    cv2.line(mask, (0, 500), (2999, 520), 255, 3)
    i2, m2 = fit_max_side(img, mask, 2500)
    assert i2.shape[:2] == m2.shape == (833, 2500)
    assert (m2 > 0).any(axis=0).mean() > 0.99      # the line is still continuous
    i3, m3 = fit_max_side(img, mask, None)
    assert m3.shape == mask.shape
