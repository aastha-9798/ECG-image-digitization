# ECG Image Digitizer (first showing) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn photos/scans of standard 12-lead paper ECGs into 12 signals (mV), measure quality on real images
by image type (learned U-Net vs. classical baseline), and get an official hidden-test score from the Kaggle
competition — then write it up.

**Architecture:** A pure-Python package `ecgimg/` holds everything testable on the laptop (metric, data contract,
mask drawing, augmentation, geometry/extraction pipeline, model definition). Heavy jobs (rendering training
images, training, evaluation on real images, submission) are thin Kaggle notebooks in `kaggle/` that import the
package from a Kaggle dataset built from this repo. A small CLI wrapper pushes notebooks and pulls outputs.

**Tech Stack:** Python, NumPy/SciPy/pandas, OpenCV (headless), PyTorch + torchvision (U-Net with ResNet-34
encoder written by us, no `segmentation_models_pytorch`), wfdb, pytest, ECG-Image-Kit (Kaggle side only),
Kaggle CLI.

**Spec:** `docs/specs/2026-11-29-image-to-signal-design.md` (approved 2026-11-30). This plan covers the
**first showing** (spec goals 1–4 and 6). Goal 5 (diagnosis check) and goal 7 (demo app) get their own plan later.

## Global Constraints

- Project root: `D:\ECG Image Digitization`. Do not modify `D:\Arrhythmia classification` (MIT-BIH project).
- Local venv `.venv` (Python 3.14 is what's installed; CPU-only torch). Local work = code, unit tests, tiny smoke runs. No bulk data on the laptop (8 GB RAM).
- Kaggle CLI: `D:\Arrhythmia classification\.venv\Scripts\kaggle.exe` (or install `kaggle` in this venv). User: `aasthachauhan8979`. Competition: `physionet-ecg-image-digitization` (joined; late submissions open). Datasets: `physionet/ptbxl-electrocardiography-database`, `physionet/ecg-image-database`.
- Kaggle limits: ≤ 9 h per run, ~30 GPU h/week; submission notebook must run with **internet off**.
- Layout supported: GE-style 3×4 panels of 2.5 s + 10 s lead II rhythm strip, 25 mm/s, 10 mm/mV. Panel order: row 1 I/aVR/V1/V4, row 2 II/aVL/V2/V5, row 3 III/aVF/V3/V6, row 4 = lead II full 10 s. Column k covers time [2.5k, 2.5k+2.5) s.
- Output contract (competition): per image, lead II has `floor(fs*10)` rows, every other lead `floor(fs*2.5)`; values in mV; **no NaN/inf** (metric rejects them). Id format `{base_id}_{row_id}_{lead}`.
- Competition score = `10*log10(mean over images of linear SNR)`; per image, signal and error power are summed over all 12 leads after per-lead alignment (time shift ≤ 0.2 s, constant vertical offset removed).
- Training images come only from PTB-XL records with `strat_fold` 1–8 (train) / 9 (val), **excluding** every PTB-XL record that appears in ECG-Image-Database `D0` and any record matched to competition train signals (Task 7).
- No public competition notebooks/solutions copied. ECG-Image-Kit is used as a tool (BSD-3), cited.
- Reported numbers must come from real images; synthetic-only numbers are labelled as such.
- **Git:** initialise a repo in Task 1. Commit only when the user asks; "checkpoint" steps below just mean "tests green, ready to commit".

## Review Focus

1. **Rotated / perspective phone photos** (`-0005`, `-0006`, `-0009`, `-0010`): the pipeline must still return all 12 leads with exact lengths, never crash. → Task 5 test `test_digitize_rotated_7deg_returns_valid_output`.
2. **Varying `fs` across test images**: output lengths must follow each image's `fs` exactly. → Task 5 test `test_output_lengths_follow_fs` (fs = 100, 250, 500, 1000).
3. **Black-and-white scans** (`-0004`, `-0012`): grid has no colour; scale estimation must still work or fall back. → Task 5 test `test_grid_scale_on_grayscale`.
4. **Empty or unreadable panel** (blank mask, heavy stain): lead filled with zeros, no NaN. → Task 5 test `test_empty_mask_gives_zero_leads_no_nan`.
5. **Huge photos** (PNG up to ~25 MB) and the 9 h limit for ~1,000 test images: cap working resolution. → Task 10 step timing check (< 20 s/image on Kaggle GPU incl. I/O).

---

### Task 1: Project scaffold, environment, Kaggle helper

**Files:**
- Create: `README.md` (stub), `.gitignore` (`.venv/`, `data/`, `outputs/`, `*.pt`, `__pycache__/`), `requirements.txt`, `pyproject.toml` (package `ecgimg`, pytest config), `ecgimg/__init__.py`, `ecgimg/kaggle_jobs.py`, `tests/test_kaggle_jobs.py`

**Interfaces:**
- Produces: `kaggle_jobs.write_kernel_metadata(folder: Path, slug: str, title: str, code_file: str, gpu: bool, internet: bool, dataset_sources: list[str], competition_sources: list[str], kernel_sources: list[str]) -> Path` (writes `kernel-metadata.json` with id `aasthachauhan8979/<slug>`); CLI `python -m ecgimg.kaggle_jobs push|status|pull <folder|slug> [--out DIR]` wrapping `kaggle kernels push/status/output`; `kaggle_jobs.build_code_dataset(out_dir: Path, slug="ecgimg-code") -> Path` (copies `ecgimg/` + `dataset-metadata.json` so notebooks can `sys.path.append('/kaggle/input/ecgimg-code')`) and CLI `python -m ecgimg.kaggle_jobs publish-code` (create or new version).

- [ ] **Step 1:** `git init`; create venv `py -3.14 -m venv .venv`; `requirements.txt`: numpy, scipy, pandas, pyarrow, opencv-python-headless, wfdb, matplotlib, pytest, torch + torchvision (CPU index `https://download.pytorch.org/whl/cpu`), kaggle. Install. Expected: `python -c "import cv2, torch, torchvision, wfdb"` succeeds.
- [ ] **Step 2: Failing test** `test_write_kernel_metadata`: writes JSON whose `id == "aasthachauhan8979/ecg-render"`, `enable_gpu is False`, `enable_internet is True`, `competition_sources == ["physionet-ecg-image-digitization"]`, `language == "python"`, `kernel_type == "notebook"`.
- [ ] **Step 3:** Run `pytest tests/test_kaggle_jobs.py -v` → FAIL (import error).
- [ ] **Step 4:** Implement `write_kernel_metadata`, `build_code_dataset`, CLI (subprocess to kaggle exe; exe path from env `KAGGLE_EXE`, default the MIT-BIH venv path).
- [ ] **Step 5:** Tests pass. Smoke: `python -m ecgimg.kaggle_jobs status` on a missing slug prints a clear error, not a traceback.
- [ ] **Step 6:** Checkpoint.

### Task 2: Competition data contract + official metric

**Files:**
- Create: `ecgimg/leads.py`, `ecgimg/metric.py`, `ecgimg/submission.py`, `tests/test_metric.py`, `tests/test_submission.py`
- Create: `scripts/fetch_fixtures.py` → downloads 3 competition train records (CSV + `-0001`, `-0003`, `-0004`, `-0005` PNG) and `train.csv` into `data/fixtures/` (≈ 100 MB max) with `kaggle competitions download -f`.

**Interfaces:**
- Produces:
  - `leads.LEADS = ['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']`; `leads.PANEL_GRID: list[list[str]]` (rows 1–3 as in Global Constraints); `leads.panel_time_window(lead) -> tuple[float,float]` (II → (0,10)).
  - `metric.score(solution: DataFrame, submission: DataFrame, row_id_column_name="id") -> float` and `metric.align_signals`, copied **verbatim** from the official Kaggle metric notebook `metric/physionet-ecg-signal-extraction-metric` (pull it with `kaggle kernels pull`), with a header comment citing the source.
  - `metric.record_snr_db(true: dict[str,np.ndarray], pred: dict[str,np.ndarray], fs: float) -> float` — single-record convenience wrapper for local evaluation (builds the two DataFrames and calls `score`).
  - `submission.load_truth(csv_path, fs) -> dict[str, np.ndarray]` — reads `train/[id]/[id].csv`, returns per-lead arrays cropped to each lead's printed window (II: 10 s; others: their 2.5 s window, taken from the non-NaN span — verify against fixture what the CSV holds outside the window).
  - `submission.to_rows(base_id: str, signals: dict[str,np.ndarray], fs: float) -> DataFrame[id, value]` enforcing exact lengths and replacing non-finite with 0.

- [ ] **Step 1:** Run `scripts/fetch_fixtures.py`; inspect one CSV (`print(df.isna().sum())`) and record in `submission.load_truth`'s docstring how non-II leads are stored.
- [ ] **Step 2: Failing tests** in `tests/test_metric.py`: the official doctest cases as pytest tests — identical submission → `60.0`; one value changed to 0.9 → `13.6291` (rounded 4); all-zero solution vs. original submission → `-384`; `align_signals` vertical-shift and time-shift cases with the official expected arrays. Plus `test_record_snr_perfect_is_60`: fixture truth vs. itself → 60.0; `test_record_snr_shift_invariant`: truth with lead II shifted 0.1 s and +0.5 mV everywhere → ≥ 25 dB.
- [ ] **Step 3: Failing tests** in `tests/test_submission.py`: `to_rows("62", sig, fs=500)` gives 5000 rows for II and 1250 for each other lead, ids like `62_0_I`, no NaN even when input contains NaN; truncates/pads (edge value) wrong-length input.
- [ ] **Step 4:** Run → FAIL. Implement. Run → PASS.
- [ ] **Step 5:** Checkpoint.

### Task 3: Synthetic training data (ECG-Image-Kit render + trace masks)

**Files:**
- Create: `ecgimg/masks.py`, `tests/test_masks.py`, `ecgimg/splits.py`, `tests/test_splits.py`, `kaggle/render/render.ipynb` (+ metadata via Task 1 helper)

**Interfaces:**
- Consumes: `leads.LEADS`, Task 1 helper.
- Produces:
  - `masks.trace_mask(config: dict, height: int, width: int, thickness: int = 3) -> np.ndarray[uint8 HxW]` — draws each lead's `plotted_pixels` as a polyline; plus `masks.lead_boxes(config) -> dict[str, (x0,y0,x1,y1)]`.
  - `splits.select_render_records(ptbxl_db: DataFrame, d0_ids: set[int], extra_exclude: set[int], n_train: int, n_val: int, seed=0) -> DataFrame[ecg_id, filename_hr, split]` — folds 1–8 → train, 9 → val, folds 10 never used; excludes `d0_ids ∪ extra_exclude`.
  - Kaggle output dataset `ecg-render-v1`: `images/{split}/{ecg_id}.png`, `masks/{split}/{ecg_id}.png`, `meta.csv` (ecg_id, split, width, height, dpi, grid colour, px_per_mm).

- [ ] **Step 1: Failing tests** `test_trace_mask_draws_polyline` (config with one lead whose `plotted_pixels` are a horizontal line from (10,50) to (90,50): mask has nonzero at row 50 cols 10–90, zero at row 10); `test_trace_mask_respects_image_size`; `test_select_render_records_excludes_d0_and_fold10` (synthetic DataFrame; no fold 10, no excluded ids, split labels correct).
- [ ] **Step 2:** Run → FAIL. Implement. Run → PASS.
- [ ] **Step 3: Render notebook** (CPU, internet on, sources: PTB-XL + ECG-Image-Database for the D0 id list). Steps inside: clone ECG-Image-Kit; `pip install` its needs without TensorFlow/spaCy (relax pins as needed); read D0 ids from `D0_*/D0_*.hea` comments (map to PTB-XL `ecg_id`; assert the mapping on 5 records by comparing signals); `select_render_records(n_train=5000, n_val=500)`; render with `gen_ecg_image_from_data.py` using `--num_columns 4 --full_mode II --store_config 2 --lead_bbox --calibration_pulse 1`, randomised `-r` in {150, 200, 300}, `--random_grid_color`, `--random_bw 0.2`, `--random_print_header 0.7`, **no** `--augment/--wrinkles/--hw_text`; draw masks with `masks.trace_mask`; write outputs. First run with `n_train=20, n_val=5`.
- [ ] **Step 4: Alignment check:** pull the 25-image smoke output; save 3 overlays (mask in green over image) to `outputs/render_check/`. Pass = trace and mask coincide visually across the whole width for all 13 traces. If they don't, fix the coordinate frame (e.g. y flipped, DPI scale) in `trace_mask` and add a regression test with the real config.
- [ ] **Step 5:** Full run (5,000 + 500). Expected: finishes < 9 h (split across 2–3 notebook runs by index range if needed); `meta.csv` row count matches images.
- [ ] **Step 6:** Checkpoint.

### Task 4: Joint augmentation

**Files:**
- Create: `ecgimg/augment.py`, `tests/test_augment.py`

**Interfaces:**
- Produces: `augment.augment(image: np.ndarray[HxWx3 uint8], mask: np.ndarray[HxW uint8], rng: np.random.Generator) -> tuple[image, mask]` — geometric ops applied identically to both (rotation ±10°, perspective jitter ≤ 6% of size, scale 0.7–1.3, crop), photometric ops image-only (brightness/contrast, colour temperature, Gaussian blur, noise, JPEG q 30–95, soft shadows/gradients, random blots/stains, crease lines, grayscale p=0.2). `augment.random_crop(image, mask, size=512, rng, trace_bias=0.8)` (80% of crops centred on trace pixels).

- [ ] **Step 1: Failing tests:** `test_geometry_keeps_mask_aligned` (image = white with black line where mask = 1; after augment, ≥ 80% of mask pixels land on dark pixels); `test_shapes_and_dtypes_preserved`; `test_deterministic_with_seed`; `test_random_crop_returns_size_and_hits_trace`.
- [ ] **Step 2:** Run → FAIL. Implement with OpenCV only. Run → PASS.
- [ ] **Step 3:** Save a 3×3 grid of augmented samples to `outputs/augment_check.png` and look at it: must look like plausible scans/photos.
- [ ] **Step 4:** Checkpoint.

### Task 5: Image → signal pipeline (geometry + extraction), with classical mask

**Files:**
- Create: `ecgimg/geometry.py`, `ecgimg/extract.py`, `ecgimg/classical.py`, `ecgimg/digitize.py`, `tests/test_geometry.py`, `tests/test_digitize.py`
- Test fixtures: 3 rendered images + configs + their source WFDB from Task 3 smoke run in `data/fixtures/synth/`.

**Interfaces:**
- Consumes: `leads.*`, `metric.record_snr_db`, `submission.to_rows`.
- Produces:
  - `geometry.estimate_px_per_mm(image) -> float` — grid period from autocorrelation/FFT of grid-enhanced image; fallback `width_px / 279.4` (landscape US Letter) when no clear period.
  - `geometry.deskew(image, mask) -> tuple[image, mask, angle_deg]` — dominant near-horizontal angle (Hough on mask/grid), rotate both.
  - `geometry.find_rows(mask) -> list[tuple[int,int]]` — 4 row bands (top→bottom) from horizontal projection.
  - `geometry.signal_x_range(mask, row_band, px_per_mm) -> tuple[int,int]` — start/end x of the 10 s rhythm strip (skipping the calibration pulse); panel boundaries = start + k·62.5 mm.
  - `extract.trace_y(prob: np.ndarray, band: tuple[int,int]) -> np.ndarray[float]` — per column, probability-weighted centre of the connected run closest to the previous column's y; gaps linearly interpolated; all-empty → NaN array.
  - `extract.to_mv(y: np.ndarray, px_per_mm: float) -> np.ndarray` — `(median(y) - y) / px_per_mm / 10`; NaN → 0.
  - `classical.trace_prob(image) -> np.ndarray[float HxW]` — approach A: dark (below Otsu on grayscale) and not red/pink-dominant.
  - `digitize.digitize(image, prob_fn: Callable[[np.ndarray], np.ndarray], fs: float) -> dict[str, np.ndarray]` — full pipeline; always returns all 12 leads with exact lengths, finite values. `digitize.max_side=2500` px working-resolution cap.

- [ ] **Step 1: Failing tests (geometry):** `test_px_per_mm_on_render` (rendered fixture at known DPI: within 3% of `dpi/25.4`); `test_grid_scale_on_grayscale` (same image converted to gray: within 5%); `test_deskew_recovers_angle` (fixture rotated 5°: |error| < 0.5°); `test_find_rows_returns_four_bands_in_order`.
- [ ] **Step 2: Failing tests (end to end):** `test_digitize_with_true_mask_snr` (prob_fn = mask from config → `record_snr_db` vs. source signal ≥ 15 dB on each fixture); `test_digitize_classical_on_clean_render` (classical prob_fn ≥ 8 dB); `test_digitize_rotated_7deg_returns_valid_output` (12 leads, exact lengths, finite; SNR ≥ 5 dB with true mask); `test_output_lengths_follow_fs` (fs ∈ {100, 250, 500, 1000}); `test_empty_mask_gives_zero_leads_no_nan`.
- [ ] **Step 3:** Run → FAIL. Implement. Run → PASS. If the 15 dB gate fails with the *true* mask, the fault is in geometry/extraction — fix before moving on (it bounds everything after).
- [ ] **Step 4:** Run classical `digitize` on the competition fixtures (`-0001`, `-0003`, `-0004`, `-0005`) and print SNR per image. No gate; record the numbers in `outputs/notes.md`.
- [ ] **Step 5:** Checkpoint.

### Task 6: Real-image evaluation harness (Kaggle) + baseline A numbers

**Files:**
- Create: `ecgimg/evaluate.py`, `tests/test_evaluate.py`, `kaggle/eval/eval.ipynb`

**Interfaces:**
- Consumes: `digitize.digitize`, `submission.load_truth`, `metric.record_snr_db`.
- Produces: `evaluate.VARIANTS = {"0001":"synthetic","0003":"colour scan","0004":"B/W scan","0005":"phone photo","0006":"photo of screen","0009":"stained/soaked photo","0010":"damaged photo","0011":"mould colour scan","0012":"mould B/W scan"}`; `evaluate.pick_eval_records(train_csv: DataFrame, exclude: set[str], n=120, seed=0) -> list[str]`; `evaluate.run(records, root, prob_fn, method_name) -> DataFrame[record, variant, variant_name, snr_db, seconds]`; `evaluate.summarise(df) -> DataFrame` (per variant: linear-mean SNR in dB as the competition does, median dB, n).
- Kaggle notebook writes `results/eval_<method>.csv` + summary.

- [ ] **Step 1: Failing tests:** `test_summarise_uses_linear_mean` (two images at 10 and 20 dB → `10*log10((10+100)/2)` = 17.40); `test_pick_eval_records_deterministic_and_excludes`.
- [ ] **Step 2:** Run → FAIL. Implement. Run → PASS.
- [ ] **Step 3:** `publish-code`, push `eval` notebook with `METHOD="classical"` (CPU, competition data attached), using the 120 records chosen once and saved to `kaggle/eval/eval_records.txt` (excluding Task 7 matches once known — rerun if the list changes). Pull results to `results/eval_classical.csv`.
- [ ] **Step 4:** Checkpoint.

### Task 7: Leakage check (competition train ↔ PTB-XL)

**Files:**
- Create: `ecgimg/leakage.py`, `tests/test_leakage.py`, `kaggle/leakage/leakage.ipynb`

**Interfaces:**
- Produces: `leakage.fingerprint(lead_ii: np.ndarray, fs: float) -> np.ndarray` (resample to 100 Hz, 10 s, z-score); `leakage.match(fps_a: ndarray[N,1000], fps_b: ndarray[M,1000], thresh=0.98) -> list[tuple[int,int,float]]` (max normalised correlation via matrix product). Output file `leakage_matches.csv` (competition id, ptbxl ecg_id, corr).

- [ ] **Step 1: Failing tests:** identical signals at 500 Hz vs 100 Hz match with corr > 0.99; unrelated random signals don't match.
- [ ] **Step 2:** Run → FAIL. Implement. Run → PASS.
- [ ] **Step 3:** Kaggle CPU notebook over all competition train records vs. all PTB-XL. Pull `leakage_matches.csv`. Matched PTB-XL ids → `extra_exclude` for Task 3 (re-render only if any of them were rendered; drop those images otherwise) and matched competition ids are excluded from evaluation records (Task 6). Note the count in `outputs/notes.md`.
- [ ] **Step 4:** Checkpoint.

### Task 8: U-Net model and training (Kaggle GPU)

**Files:**
- Create: `ecgimg/model.py`, `ecgimg/train.py`, `tests/test_model.py`, `kaggle/train/train.ipynb`

**Interfaces:**
- Consumes: `augment.augment`, `augment.random_crop`, render dataset `ecg-render-v1`.
- Produces: `model.TraceUNet(pretrained: bool = True)` — torchvision ResNet-34 encoder, 4 decoder stages with skip connections, 1-channel logits at input resolution; `model.load(path, device) -> TraceUNet`; `model.predict_prob(net, image: np.ndarray, tile=1024, overlap=128, device) -> np.ndarray[HxW float]` (tiled, padded to /32). `train.main(cfg)`: crops 512, batch 16, BCE + Dice, AdamW lr 3e-4 cosine, mixed precision, epochs 15 (cap), keep best by val Dice, saves `trace_unet.pt` (state_dict + cfg) every epoch.
- Kaggle output dataset `ecg-trace-unet-v1` containing `trace_unet.pt`.

- [ ] **Step 1: Failing tests:** `test_unet_output_shape` (input 1×3×512×512 → 1×1×512×512, `pretrained=False`); `test_predict_prob_tiles_match_full` (random small net: tiled vs. untiled on 600×900 image differ < 1e-4 in the interior); `test_train_one_step_reduces_loss` (8 synthetic crops, 5 steps on CPU).
- [ ] **Step 2:** Run → FAIL. Implement. Run → PASS.
- [ ] **Step 3:** Push train notebook (GPU, internet on for ImageNet weights) with `epochs=1, n_images=200`; confirm it runs and logs Dice. Then full run. Expected: val Dice clearly above the classical mask's Dice on the same val renders (compute both in the notebook and log them).
- [ ] **Step 4:** Pull `trace_unet.pt` into `models/` (git-ignored). Local check: `predict_prob` on a fixture runs on CPU and the overlay looks right (`outputs/unet_check.png`).
- [ ] **Step 5:** Checkpoint.

### Task 9: Learned pipeline (B) on real images

**Files:**
- Modify: `kaggle/eval/eval.ipynb` (add `METHOD="unet"`, GPU, attach `ecg-trace-unet-v1`)
- Create: `results/` CSVs

- [ ] **Step 1:** Push eval with `METHOD="unet"` on the same `eval_records.txt`. Pull `results/eval_unet.csv`.
- [ ] **Step 2:** Produce `results/summary_by_variant.csv` (classical vs. U-Net per variant + overall). Expected: U-Net ≥ classical overall; any variant where it isn't goes in `outputs/notes.md` with a sample image.
- [ ] **Step 3:** If time allows one improvement round, pick the worst variant, look at 5 failures, make one targeted fix (augmentation or geometry), retrain/re-eval once. Record before/after.
- [ ] **Step 4:** Checkpoint.

### Task 10: Official score (late submission)

**Files:**
- Create: `kaggle/submit/submit.ipynb`

**Interfaces:**
- Consumes: `digitize.digitize`, `model.predict_prob`, `submission.to_rows`; inputs: competition data, `ecgimg-code`, `ecg-trace-unet-v1`.

- [ ] **Step 1:** Notebook reads `test.csv`, digitizes each `test/{id}.png` with the U-Net at that id's `fs`, writes `submission.parquet` (`id`, `value`). Internet **off**, GPU on. Guard: any exception for an image → all-zero leads for that image (never fail the whole run); log count.
- [ ] **Step 2:** Locally, run the notebook's main function on the fixture `test`-shaped input (fabricate a 2-image test.csv from fixtures) and validate with `metric.score` against truth; check row count matches `sample_submission.parquet` shape logic.
- [ ] **Step 3:** Push; check runtime < 20 s/image on the public test images in the log and total < 9 h projected. **Tell the user before submitting**, then submit: `kaggle competitions submit physionet-ecg-image-digitization -k aasthachauhan8979/<slug> -v <version> -f submission.parquet -m "unet v1"`. Record public/private scores in `results/official_score.md` with the leaderboard context (1st 23.5, 10th 22.0, 100th 18.4, median 16.5 dB on the public board).
- [ ] **Step 4:** Optional: also submit the classical method once, for the same comparison on the hidden test.
- [ ] **Step 5:** Checkpoint.

### Task 11: Figures and write-up

**Files:**
- Create: `ecgimg/figures.py`, `scripts/make_figures.py`, `figures/*.png`, `README.md` (full), `docs/results.md`

- [ ] **Step 1:** Figures: (a) pipeline diagram-style example: photo → mask → recovered 12 leads; (b) overlays of recovered vs. true signals for one scan and one phone photo; (c) bar chart SNR by image type, classical vs. U-Net; (d) 2–3 honest failure cases. Same visual style as the MIT-BIH project figures.
- [ ] **Step 2:** `README.md`: what it does, results table (real images by type + official score with leaderboard context), how it works (plain language), data and credits (ECG-Image-Kit, ECG-Image-Database, competition, PTB-XL), limits (layout restriction, photos/perspective, no Indian printouts yet, research prototype), how to run.
- [ ] **Step 3:** Re-read every number in README against `results/*.csv` and `official_score.md`; every claim checked against "What the user has already told the recruiter" in the spec.
- [ ] **Step 4:** Checkpoint; hand over to the user with a 3-line summary they could send.
