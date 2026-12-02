"""Figures for the write-up: overlays, recovered vs true signals, SNR by image type, failure cases."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ecgimg.leads import LEADS  # noqa: E402
from ecgimg.metric import align_signals  # noqa: E402

BLUE, RED, GREY, INK = "#2563eb", "#dc2626", "#9ca3af", "#111827"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "figure.dpi": 110})


def overlay(image: np.ndarray, prob: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """Image with predicted trace pixels painted blue (BGR)."""
    out = image.copy()
    out[prob > thr] = (235, 99, 37)
    return out


def save_pipeline_example(image: np.ndarray, prob: np.ndarray, signals: dict, truth: dict, fs: float,
                          path: Path, title: str) -> None:
    """Photo -> detected trace -> recovered leads, in one figure."""
    fig = plt.figure(figsize=(14, 8.5))
    gs = fig.add_gridspec(4, 6, height_ratios=[1.6, 1, 1, 1])
    for k, (img, t) in enumerate([(image, "Input image"), (overlay(image, prob), "Trace found by the U-Net")]):
        ax = fig.add_subplot(gs[0, 3 * k:3 * k + 3])
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(t)
        ax.axis("off")
    short = ["I", "aVR", "V1", "V4", "aVL", "V2", "V5", "III", "aVF", "V3", "V6"]
    for i, lead in enumerate(short):
        _plot_lead(fig.add_subplot(gs[1 + i // 6, i % 6]), truth[lead], signals[lead], fs, lead)
    ax = fig.add_subplot(gs[3, :])
    _plot_lead(ax, truth["II"], signals["II"], fs, "II (rhythm strip, 10 s)")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_lead(ax, true: np.ndarray, pred: np.ndarray, fs: float, name: str) -> None:
    a = align_signals(np.asarray(true, float).copy(), np.asarray(pred, float).copy(), int(fs * 0.2))
    t = np.arange(len(true)) / fs
    ax.plot(t, true, color=GREY, lw=1.6, label="true")
    ax.plot(t, a, color=BLUE, lw=0.9, label="recovered")
    ax.set_title(name, fontsize=9, loc="left")
    ax.set_yticks([])
    ax.tick_params(labelsize=7)


def save_snr_by_type(summary: pd.DataFrame, path: Path, official: float | None = None) -> None:
    """Grouped bars: competition-style SNR (dB) per image type, classical vs U-Net."""
    s = summary[summary.variant != "ALL"]
    piv = s.pivot_table(index=["variant", "variant_name"], columns="method", values="snr_db_competition")
    piv = piv.sort_index()
    names = [n for _, n in piv.index]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(names) + 1.5))
    h = 0.38
    if "classical" in piv:
        ax.barh(y + h / 2, piv["classical"], h, color=GREY, label="Colour rule (approach A)")
    if "unet" in piv:
        ax.barh(y - h / 2, piv["unet"], h, color=BLUE, label="U-Net (approach B)")
        for yi, v in zip(y, piv["unet"]):
            ax.text(max(v, 0) + 0.3, yi - h / 2, f"{v:.1f}", va="center", fontsize=8, color=INK)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("SNR (dB, competition metric) — higher is better")
    if official is not None:
        ax.set_title(f"Signal recovery by image type  ·  official hidden-test score {official:.2f} dB", loc="left")
    else:
        ax.set_title("Signal recovery by image type", loc="left")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
