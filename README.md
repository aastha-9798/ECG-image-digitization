# ECG Image → Signal Digitizer

Turns a scan or photo of a paper 12-lead ECG back into digital signals (mV over time, one array per lead).

**How it works**

1. **Find the paper.** In photos, everything off the sheet (cloth, desk, monitor) is masked out.
2. **Find the trace.** A U-Net (ResNet-34 encoder) labels every pixel as waveform ink or not.
3. **Read the paper.** The printed grid gives the scale: 25 mm = 1 s and 10 mm = 1 mV. Time is read from
   the grid row by row, because scanners stretch paper unevenly.
4. **Split into leads.** The standard 3×4 layout (with or without a 10 s lead II rhythm strip) gives the
   12 signals.

The model was trained only on 4,000 computer-generated ECG images made with
[ECG-Image-Kit](https://github.com/alphanumericslab/ecg-image-kit). It was tested on 1,080 real scans and
photos from the
[PhysioNet ECG-Image Digitization challenge](https://www.kaggle.com/competitions/physionet-ecg-image-digitization),
120 for each image type. None of the test records were used to make training images.

## Results

The score is the challenge metric: signal-to-noise ratio in dB. Higher is better, and +3 dB halves the error.

| Image type | Colour-threshold baseline | First U-Net | Current version |
|---|---:|---:|---:|
| Synthetic (never printed) | 11.5 | 14.3 | 13.5 |
| Colour scan | −11.4 | 4.7 | 12.1 |
| B/W scan | −3.9 | 3.2 | 9.6 |
| Mould-damaged colour scan | −12.1 | 4.1 | 10.9 |
| Mould-damaged B/W scan | −4.9 | 2.4 | 7.9 |
| Phone photo | −7.0 | 1.2 | 6.4 |
| Photo of a screen | −5.9 | −8.2 | 7.5 |
| Stained photo | −11.1 | −10.1 | 6.4 |
| Damaged photo | −6.1 | 2.8 | 7.2 |
| **All 1,080 images** | **2.5** | **6.4** | **9.8** |

A single GPU takes about 2.5 s per image. The full per-image results are in [results/](results/).

**What moved the score:** these problems were found by diagnosing real images stage by stage.

- **Scanner stretch.** Paper is squeezed by up to 7% near the edge, so later leads drifted in time.
  Fix: a per-row grid ruler.
- **Photo backgrounds.** The network fired on cloth and desks. Fix: paper detection, plus fine-tuning with
  varied backgrounds.
- **Grid scale.** Moiré in screen photos and small web images can make the grid look 2–4× off.
  Fix: cross-check the grid against the length of the 10 s strip.

**Known limits:**

- Photos taken at an angle (perspective) are the main remaining error on phone photos.
- Only the 3×4 layout is supported. Other layouts (6×2, three rhythm strips) and paper speeds other than
  25 mm/s are not.

## Getting started

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # on Linux/macOS: .venv/bin/pip
```

**Model weights:** download `trace_unet.pt` from the latest
[GitHub release](../../releases) and put it at `models/trace_unet.pt`.

**Demo app.** You can upload any ECG image, or browse the real test images if you have fetched them.

```bash
streamlit run app.py
```

**Tests.** Some tests need the real test images. Fetch them first, which needs a Kaggle account that has
joined the competition:

```bash
python scripts/fetch_fixtures.py
python scripts/demo_cache.py        # optional: precompute the app's sample images
pytest
```

## Repository layout

| Path | What's there |
|---|---|
| `ecgimg/` | The digitizer: `geometry.py` (paper, grid, rows), `extract.py` (trace → mV), `digitize.py` (whole pipeline), `model.py` / `train.py` (U-Net), `augment.py`, `metric.py` (challenge metric) |
| `app.py` | Streamlit demo |
| `kaggle/` | GPU jobs run on Kaggle: rendering training data, training, fine-tuning, evaluation, submission |
| `scripts/` | Fetching fixtures, per-stage diagnosis on real images, demo cache |
| `tests/` | Unit and end-to-end tests |
| `results/` | Evaluation summaries |
| `docs/` | Design spec and implementation plan |

Data comes from PhysioNet (PTB-XL and the ECG-Image-Digitization challenge). It is not redistributed here.
