# Design: ECG image → signal converter (model 1, first version)

Date: 2026-11-29 · Status: **approved 2026-11-30** · Project folder: `D:\ECG Image Digitization`
(separate from the MIT-BIH project at `D:\Arrhythmia classification`). Competition joined; late submissions confirmed open.

## 1. Intent and why

The recruiter (an ECG company targeting tier 2–3 Indian hospitals that only have paper 12-lead printouts) asked
to "build the proposed 2 models to start with and see how the result is looking like", with a GPU offered only
if the internship goes ahead. This is model 1: **turn a photo or scan of a paper 12-lead ECG into 12 digital
signals.** Model 2 (classifying directly from the image) is a later, separate design.

The goal is **credible foundation work the company could build on**, shown soon. The user's words: "keep it
simple but not very naive", results should be "promising" and "something they can rely upon for further
building", without spending long before showing it.

"Credible" here means:
- a **learned** model (not just colour thresholds), working on **real** scans and photos, not only synthetic images;
- **honest, standard numbers** that can be placed next to published results;
- a clear statement of what works, what doesn't yet, and why.

## 2. Goals, non-goals, anti-goals

**Goals**
1. A digitizer: image in → 12 leads in millivolts at the requested sampling rate.
2. Measured quality on **real** images, broken down by image type (clean scan, B/W scan, phone photo, photo of a
   screen, stained, damaged, mould).
3. An **official score** on the hidden test set of the Kaggle competition "PhysioNet – Digitization of ECG
   Images" (late submission), placed against its leaderboard.
4. A classical baseline (approach A) run through the same pipeline, to show what the learned model adds.
5. **Does the diagnosis survive digitization?** A small PTB-XL classifier scored on clean signals vs. signals our
   digitizer recovered from real scans/photos of the same ECGs.
6. A short results write-up (README section + figures) the user can send, in the same style as the MIT-BIH project.
7. *Stretch (only if time is left, our call):* a small Streamlit page (upload image → recovered leads overlaid),
   running the U-Net on CPU from a checkpoint pulled from Kaggle. Not required for the first showing.

**Non-goals (first version)**
- Layouts other than the standard GE-style 3×4 grid of 2.5 s panels + one 10 s lead II rhythm strip,
  25 mm/s, 10 mm/mV.
- The Akershus thermal-paper subset (D2: different 2-image, 5 s layout).
- Handwriting-style synthetic augmentation (needs TensorFlow + a large model; skipped).
- Model 2, PULSE-7B, ensembling, EF/stroke prediction.
- Beating the competition winners.

**Anti-goals (would be a failure even if it "works")**
- Reporting only synthetic-image results, or hiding the image types where it fails.
- Any test image whose underlying ECG was used for training (leakage) in a number we report.
- Copying public competition notebooks/solutions. Everything is our own code; we may cite them.
- Claims that contradict what the user already told the recruiter.

**What the user has already told the recruiter (must not be contradicted):**
- The MIT-BIH project: Transformer, single lead, normal vs abnormal beats, filtering, class imbalance, Python/PyTorch.
- For this work: the approach is image → signal plus a model on the image directly; data mainly PTB-XL,
  ECG-Image-Kit, ECG-Image-Database; public data is mostly European, so Indian printouts may look different;
  first version runs on free Kaggle/Colab GPUs, "a smaller version to begin with"; "I'll get back to you with updates".
- No accuracy figures, layout coverage or phone-photo performance have been promised.

**Target-hospital images:** none so far (the user asked the recruiter for samples). The write-up says this plainly;
if samples arrive, they get their own evaluation row and a layout check.

## 3. Constraints

- **Compute:** user's laptop has no GPU, i5-10210U, 8 GB RAM, Python 3.14 venv. All GPU training and all work on
  the large image sets runs on **Kaggle notebooks** (free GPU, ~30 h/week, 9 h max per run, internet must be
  off for competition submissions). The laptop is for writing code, tiny CPU smoke tests, and analysis.
- **Workflow:** code lives in this repo; notebooks/scripts are pushed with the Kaggle CLI (already installed in
  `.venv`, token in `~/.kaggle/access_token`, connection verified); outputs are pulled back the same way.
- **User actions needed:** join the competition on the Kaggle website (accepting its rules is the user's step),
  and keep the Kaggle phone verification (needed for GPU) in place.
- **Time:** about a week of work before showing results.
- **Data never comes down to the laptop in bulk** (competition train images ≈ tens of GB; ECG-Image-Database
  ≈ 35 GB). Attach them to Kaggle notebooks instead.

## 4. Data (verified 2026-11-29)

| Data | Where | What we use it for |
|---|---|---|
| **PTB-XL 1.0.3** (21,799 12-lead 10 s ECGs, 500 Hz, labels, `strat_fold` 1–10) | Kaggle `physionet/ptbxl-electrocardiography-database` | Signals to render **synthetic training images**; labels for the classifier |
| **ECG-Image-Kit** (BSD-3) | GitHub `alphanumericslab/ecg-image-kit` | Renders printouts from WFDB signals; with `--store_config 2` writes per-lead `plotted_pixels`, `lead_bounding_box`, grid info to JSON → exact trace masks |
| **Competition data** (CC BY 4.0, commercial use allowed) | Kaggle competition `physionet-ecg-image-digitization` (closed 22 Jan 2026, 1,424 teams) | `train/[id]/`: ground-truth CSV + 9 image variants per ECG (`-0001` synthetic, `-0003` colour scan, `-0004` B/W scan, `-0005` phone photo, `-0006` photo of screen, `-0009` stained, `-0010` damaged, `-0011/12` mould). **Real-image validation set.** Hidden test (~1,000 images) for the official score |
| **ECG-Image-Database** (CC BY-ND 4.0) | Kaggle `physionet/ecg-image-database` | `D0/` = 977 **PTB-XL** records, each with WFDB signal + several real image variants → end-to-end diagnosis check (goal 5) |

Competition metric (official): per ECG, align prediction to truth (time shift ≤ 0.2 s by cross-correlation,
remove constant vertical offset), sum signal power and error power over all 12 leads, SNR per ECG, average,
in dB. Lead II is scored over 10 s, the other leads over their 2.5 s panel only.
Public leaderboard: 1st 23.5 dB, 10th 22.0, 100th 18.4, median 16.5 (note: many entries cluster near ~18 dB,
likely around a shared public notebook).

## 5. Approaches considered (picked: B)

- **A. Classical only:** remove grid by colour, trace the dark line column by column. Fast, no training, but
  breaks on shadows, stains, faded/yellow-lit photos, text over the trace, and overlapping leads. Naive on its own.
- **B. Learned trace segmentation (picked):** a U-Net, trained on ECG-Image-Kit renders of PTB-XL where every
  trace pixel is known, finds the trace; simple geometry steps around it straighten, calibrate and cut the leads.
  Evaluated on real images. Same family as the 2024 Challenge winner (SignalSavants), smaller.
- **C. Reuse a winning solution:** fastest to strong numbers, but shows running someone else's model rather than
  building one, and is heavy for free GPUs. Kept only as a reference to compare against.

A is kept as **the baseline** inside B's pipeline (only the "which pixels are trace" step differs), so the
comparison isolates what learning adds. The user picked B after the difference was explained.

## 6. Design

### 6.1 Synthetic training data
- Render a few thousand PTB-XL ECGs (target ~4–6k images; builder may scale) with ECG-Image-Kit in the standard
  layout (`--num_columns 4`, `--full_mode II`, calibration pulse on), with **varied resolution, grid colour
  (red/pink/brown and B/W), padding and printed header text**, but **no geometric distortion inside the kit**.
- From `plotted_pixels` draw a **trace mask** (polyline per lead, a few px wide). Also keep lead bounding boxes.
- Apply **our own augmentations jointly to image and mask** (so masks stay aligned): rotation, perspective warp,
  scale, crop, blur, noise, JPEG, brightness/colour temperature, shadows/gradients, stains/blots, creases.
  Reason: we can't trust that the kit's own distortions update `plotted_pixels`.
- Use only PTB-XL records **not** in ECG-Image-Database `D0` (match by record id; builder verifies the mapping
  from the `.hea` comments) and keep classifier test-fold patients out as well (see 6.4).

### 6.2 Segmentation model
- U-Net with an ImageNet-pretrained encoder (e.g. ResNet-34 via `segmentation_models_pytorch`), trained on
  Kaggle GPU on tiles/resized images. Output: trace-pixel probability. Builder chooses resolution, loss
  (e.g. BCE + Dice), epochs.
- Optional second output channel for grid lines if it helps deskewing (builder's call).

### 6.3 Image → signal pipeline (shared by A and B)
1. **Normalise:** resize; estimate rotation (and, where possible, perspective) from grid lines / trace mask and
   warp the image upright.
2. **Calibrate:** measure grid spacing → px per mm → seconds and mV (25 mm/s, 10 mm/mV).
3. **Trace pixels:** U-Net mask (B) or colour threshold (A).
4. **Layout:** find the 4 rows (3 lead rows + rhythm strip) from the mask; split lead rows into 4 panels of
   2.5 s at the calibrated positions, skipping the calibration pulse; assign standard lead order
   (I/aVR/V1/V4, II/aVL/V2/V5, III/aVF/V3/V6; bottom row = lead II, 10 s).
5. **Extract:** per panel, column-wise trace position (probability-weighted centre, gaps interpolated) → mV
   relative to the panel's baseline → resample to the requested `fs`.
6. **Output:** competition format (`{id}_{row}_{lead}` → mV) and WFDB/NumPy for internal use.

### 6.4 Diagnosis check (small)
- 1-D CNN (e.g. small ResNet) on PTB-XL, **5 superclasses** (NORM, MI, STTC, CD, HYP), multi-label, standard
  split (folds 1–8 train, 9 val, 10 test).
- Trained on **"printout-shaped" input**: each lead keeps only the 2.5 s window it would show on paper, lead II
  keeps 10 s (rest zero), because that's all a digitizer can recover. Light noise augmentation.
- Scored (macro AUC, per-class AUC) on: PTB-XL fold 10 clean; ECG-Image-Database D0 records → clean signals vs.
  signals digitized from their real scans vs. photos. D0 patients excluded from classifier training.
  The drop from clean → digitized is the headline for "does the diagnosis survive".

### 6.5 Evaluation and what we report
- **Local, real images** (competition train set, ECGs never used for training): SNR with a re-implementation of
  the official metric, per image type, **B vs. A**.
- **Official:** late submission of a Kaggle notebook (internet off, ≤ 9 h) → hidden-test SNR, shown against the
  leaderboard percentiles above. If late submissions turn out to be closed, report the local numbers only and say so.
- **Diagnosis check:** 6.4 numbers.
- **Figures:** example overlays (image + recovered trace), recovered vs. true signals per lead, SNR by image type
  (bar chart), failure examples.
- **Write-up:** a README section / short doc in plain language, honest about limits (photos/perspective, damage,
  layout restriction, domain shift to Indian printouts).

### 6.6 Code layout (proposal)
- Own project folder `D:\ECG Image Digitization` with its own venv, README and requirements.
- `ecgimg/` package (render, masks, augment, model, pipeline, metric, classifier).
- `kaggle/` folder with one notebook per job (render data, train U-Net, evaluate, submit, classifier) and their
  `kernel-metadata.json`.
- Tests for the metric re-implementation (compare with the official metric notebook on a few cases) and for the
  geometry steps on synthetic images with known answers.
- The MIT-BIH project stays untouched.

## 7. Risks
- **ECG-Image-Kit installs:** its pins target Python 3.9–3.10 (TensorFlow, spaCy only for handwriting). We
  install it without the handwriting extras on Kaggle (or a 3.10 env); some pins may need loosening.
- **Phone photos and perspective** are the hardest part; expect clearly lower SNR there. Reported, not hidden.
- **Time limits:** Kaggle runs ≤ 9 h and ~30 GPU h/week; keep training runs short and checkpointed.
- **Leakage:** the competition's "fresh data" may overlap PTB-XL; if competition train signals match PTB-XL
  records used for synthetic training, exclude them from local validation (builder checks by signal matching).
- **Public-notebook overlap:** scores near ~18 dB are common because of shared notebooks. We write our own and
  say so; our number may be lower than the crowd, and that's acceptable if it's honest and explained.

## 8. Left to the builder
Exact image resolution/tiling, augmentation strengths, U-Net encoder/loss/epochs, deskew method, how many
synthetic images, classifier architecture details, figure styling, notebook split.

## 9. Priorities if time runs short (user's decision)
**First showing = the digitizer:** goals 1–4 (digitizer, per-type SNR on real images, baseline A comparison,
official Kaggle score) + figures/write-up (goal 6). The **diagnosis check (goal 5) comes after**, as the first
update to the recruiter. The demo app (goal 7) is last.

## 10. Order of work (rough)
1. Data access + render a small synthetic set + masks; metric re-implementation with tests.
2. Pipeline steps 1–6 with the classical mask (A) end to end on a few real images → first SNR numbers.
3. Train the U-Net on Kaggle; swap it in (B); per-type SNR B vs. A.
4. Late submission for the official score.
5. Classifier + diagnosis check.
6. Figures + write-up.
