"""Interactive demo: turn a photo or scan of a paper ECG into 12 digital signals.

    streamlit run app.py
"""
import io
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ecgimg import digitize as D, geometry
from ecgimg.leads import LEADS, PANEL_GRID, RHYTHM_LEAD
from ecgimg.metric import align_signals, record_snr_db
from ecgimg.submission import load_truth

ROOT = Path(__file__).resolve().parent
COMP = ROOT / "data" / "fixtures" / "comp" / "train"
CACHE = ROOT / "outputs" / "demo_prob"
MODEL = ROOT / "models" / "trace_unet.pt"
BLUE, TRUE_C, INK2, GRID = "#2a78d6", "#b4b3ad", "#52514e", "#e4e3df"
TYPES = {"0001": "Synthetic (never printed)", "0003": "Colour scan", "0004": "B/W scan",
         "0005": "Phone photo", "0006": "Photo of a screen", "0009": "Stained photo",
         "0010": "Damaged photo", "0011": "Mould-damaged colour scan", "0012": "Mould-damaged B/W scan"}

st.set_page_config(page_title="ECG Image Digitizer", page_icon="🫀", layout="wide")


@st.cache_resource
def get_model():
    from ecgimg.model import load
    return load(str(MODEL))


@st.cache_data
def fs_table():
    return pd.read_csv(ROOT / "data" / "fixtures" / "comp" / "train.csv").set_index("id")["fs"].to_dict()


def fit(image):
    h, w = image.shape[:2]
    s = min(1.0, D.MAX_SIDE / max(h, w))
    return cv2.resize(image, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else image


@st.cache_data(show_spinner=False)
def run(image_bytes: bytes, fs: float, cache_name: str | None):
    """Image -> (resized image, trace probability, 12 signals, report, seconds)."""
    image = fit(cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR))
    t0 = time.time()
    cached = CACHE / f"{cache_name}.npy" if cache_name else None   # precomputed for the real test images
    if cached is not None and cached.exists():
        prob = np.load(cached).astype(np.float32)
    else:
        from ecgimg.model import predict_prob
        prob = predict_prob(get_model(), image).astype(np.float32)
    signals, report = D.digitize_report(image, lambda im: prob, fs)
    return image, prob, signals, report, time.time() - t0


def overlay(image, prob):
    m = (prob > 0.5) & (geometry.paper_region(image) > 0)
    m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    out = image.copy()
    out[m] = (214, 120, 42)
    return out


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def ecg_figure(signals, truth, fs, strip=True):
    """The 12 leads in printout order (3 rows x 4 columns, 2.5 s each), plus the 10 s lead II strip if the
    page has one."""
    n_rows = 4 if strip else 3
    specs = [[{}] * 4] * 3 + ([[{"colspan": 4}, None, None, None]] if strip else [])
    names = [l for row in PANEL_GRID for l in row]
    names = [n if n != RHYTHM_LEAD else "II (2.5 s)" for n in names] + (["II · 10 s rhythm strip"] if strip else [])
    fig = make_subplots(rows=n_rows, cols=4, specs=specs, subplot_titles=names, vertical_spacing=0.07,
                        horizontal_spacing=0.03)
    cells = [(r, k, lead) for r, row in enumerate(PANEL_GRID) for k, lead in enumerate(row)]
    if strip:
        cells.append((3, 0, RHYTHM_LEAD))
    for r, k, lead in cells:
        pred = np.asarray(signals[lead], float)
        if lead == RHYTHM_LEAD and r < 3:      # the 2.5 s lead II panel is read from the strip
            pred = pred[int(k * 2.5 * fs):int((k + 1) * 2.5 * fs)] if len(pred) > 2.5 * fs else pred
            tru = None if truth is None else np.asarray(truth[lead], float)[:len(pred)]
        else:
            tru = None if truth is None else np.asarray(truth[lead], float)
        if tru is not None:
            pred = np.nan_to_num(align_signals(tru.copy(), pred.copy(), int(fs * 0.2)))
            t = np.arange(len(tru)) / fs
            fig.add_trace(go.Scatter(x=t, y=tru, line=dict(color=TRUE_C, width=4), name="true signal",
                                     showlegend=(r, k) == (0, 0), hoverinfo="skip"), row=r + 1, col=k + 1)
        t = np.arange(len(pred)) / fs
        fig.add_trace(go.Scatter(x=t, y=pred, line=dict(color=BLUE, width=1.4), name="recovered from image",
                                 showlegend=(r, k) == (0, 0),
                                 hovertemplate="%{x:.2f} s · %{y:.2f} mV<extra></extra>"), row=r + 1, col=k + 1)
    fig.update_layout(height=180 * n_rows, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="#fcfcfb",
                      legend=dict(orientation="h", y=1.06, x=0), hovermode="closest")
    fig.update_xaxes(gridcolor=GRID, showticklabels=False)
    fig.update_xaxes(showticklabels=True, title_text="seconds", row=n_rows, col=1)
    fig.update_yaxes(gridcolor=GRID, showticklabels=False, zeroline=False)
    return fig


# ---------------------------------------------------------------- sidebar
samples = sorted(p for p in COMP.glob("*/*.png"))
with st.sidebar:
    st.header("Input")
    choices = (["Real test image"] if samples else []) + ["Upload your own"]   # samples need fetch_fixtures.py
    mode = st.radio("Image", choices, label_visibility="collapsed")
    truth, fs, cache_name, kind = None, 500.0, None, "Uploaded image"
    if mode == "Real test image":
        pick = st.selectbox("Real scan or photo (never seen in training)", samples,
                            index=next((i for i, p in enumerate(samples) if p.stem == "7663343-0005"), 0),
                            format_func=lambda p: f"{TYPES.get(p.stem.split('-')[1], '?')}  ·  ECG {p.stem.split('-')[0]}")
        image_bytes = pick.read_bytes()
        rec = pick.stem.split("-")[0]
        fs = float(fs_table()[int(rec)])
        truth = load_truth(COMP / rec / f"{rec}.csv", fs)
        cache_name, kind = pick.stem, TYPES.get(pick.stem.split("-")[1], "?")
    else:
        up = st.file_uploader("Photo or scan of a 12-lead ECG (3×4 layout, with or without a rhythm strip)",
                              type=["png", "jpg", "jpeg"])
        fs = float(st.number_input("Output sampling rate (Hz)", 100, 1000, 500, 50))
        if up is None:
            st.info("Upload an image to digitize it.")
            st.stop()
        image_bytes = up.getvalue()
    st.caption("Real images: PhysioNet ECG-Image Digitization challenge (Kaggle). The model was trained only on "
               "computer-generated ECG images; these real records were excluded from training.")

# ---------------------------------------------------------------- header
st.title("ECG Image → Signal Digitizer")
st.markdown("Upload a scan or photo of a paper ECG and get the **12 leads back as digital signals** (mV over time). "
            "Pipeline: find the paper → **U-Net** marks the waveform ink → read the printed grid for time and "
            "voltage scale → split into the 12 lead panels.")

tab_run, tab_res, tab_how = st.tabs(["Digitize", "Test results", "How it works"])

with tab_run:
    with st.spinner("Digitizing… (the U-Net runs on CPU here, so a new image takes a little while)"):
        image, prob, signals, report, secs = run(image_bytes, fs, cache_name)
    score = record_snr_db(truth, signals, fs) if truth is not None else None
    st.markdown(f"**{kind}**")
    n_ok = len(LEADS) - len(report["flat"])
    if not report["ok"]:
        st.error(f"No signal recovered. {report['message']} Supported: the standard 3×4 printout, "
                 "with or without a 10 s rhythm strip below.")
    elif report["flat"]:
        st.warning(f"{report['message']} These leads could not be read and are flat: "
                   f"{', '.join(report['flat'])}.")
    elif report["layout"] == D.NO_STRIP:
        st.info(report["message"])
    c2, c3, c4 = st.columns(3)
    c2.metric("Leads recovered", f"{n_ok} / 12")
    c3.metric("Sampling rate", f"{fs:.0f} Hz")
    c4.metric("Score vs. true ECG", f"{score:.1f} dB" if score is not None else "n/a",
              help="Signal-to-noise ratio, the challenge metric. Higher is better; +3 dB = half the error. "
                   "Average over 1,080 real test images: 9.8 dB.")
    a, b = st.columns(2)
    a.image(rgb(image), caption="Input image", use_container_width=True)
    b.image(rgb(overlay(image, prob)), caption="Waveform found by the U-Net (blue)", use_container_width=True)
    st.subheader("Recovered 12-lead ECG")
    st.plotly_chart(ecg_figure(signals, truth, fs, strip=report["layout"] != D.NO_STRIP), use_container_width=True, config={"displayModeBar": False})
    if truth is not None:
        st.caption("Grey: the original digital recording. Blue: what was read from the image "
                   "(shifted by at most 0.2 s and a constant offset, as the challenge metric allows).")
    out = pd.concat({lead: pd.Series(signals[lead]) for lead in LEADS}, axis=1)
    buf = io.StringIO()
    out.to_csv(buf, index_label="sample")
    st.download_button("Download signals (CSV, mV)", buf.getvalue(), file_name="ecg_signals.csv", mime="text/csv")

with tab_res:
    st.markdown("Scored on **1,080 real images** (120 per type) the model never saw in training.")
    v1 = pd.read_csv(ROOT / "results" / "summary_by_variant.csv", dtype={"variant": str})
    cur = pd.read_csv(ROOT / "results" / "summary_unetft.csv", dtype={"variant": str})
    tbl = pd.DataFrame({
        "Image type": [TYPES.get(v, "All images") for v in cur.variant],
        "Colour-threshold baseline": v1[v1.method == "classical"].snr_db_competition.values,
        "First U-Net": v1[v1.method == "unet"].snr_db_competition.values,
        "Current version": cur.snr_db_competition.values,
    })
    fig = go.Figure()
    body = tbl[tbl["Image type"] != "All images"]
    for col, color in [("First U-Net", "#9cc3ee"), ("Current version", BLUE)]:
        fig.add_trace(go.Bar(y=body["Image type"], x=body[col], name=col, orientation="h", marker_color=color,
                             hovertemplate="%{y}: %{x:.1f} dB<extra>" + col + "</extra>"))
    fig.update_layout(barmode="group", height=480, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="#fcfcfb",
                      legend=dict(orientation="h", y=1.08, x=0), xaxis_title="dB (higher is better)",
                      yaxis=dict(autorange="reversed"))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=INK2)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.dataframe(tbl.style.format({c: "{:.1f}" for c in tbl.columns[1:]}), hide_index=True,
                 use_container_width=True)
    st.caption("About 2.5 s per image on a single GPU.")

with tab_how:
    st.markdown("""
**1. Find the paper.** In photos, everything off the sheet (cloth, desk, monitor) is masked out.

**2. Find the trace.** A U-Net (ResNet-34 encoder) labels each pixel as waveform ink or not. It was trained on
4,000 computer-generated ECG images with heavy augmentation: blur, noise, rotation, and pages placed on varied
backgrounds.

**3. Read the paper.** The printed grid gives the scale (25 mm = 1 s, 10 mm = 1 mV). Time is read from the grid
**row by row**, because scanners stretch paper unevenly.

**4. Split into leads.** The standard 3×4 layout plus the 10 s lead II rhythm strip gives 12 signals.

**What I diagnosed and fixed on real images**
- *Scanner stretch:* up to 7% squeeze near the page edge → per-row grid ruler (colour scans 4.7 → 12.1 dB).
- *Photo backgrounds:* the network fired on cloth and desks → paper detection + retraining with backgrounds
  (stained photos −10.1 → 6.4 dB).
- *Screen photos:* moiré made the grid look half its size → cross-check against the strip length
  (−8.2 → 7.5 dB).

**Next:** perspective correction for angled phone photos, fine-tuning on real scans, and checking that the
recovered ECG gives the same diagnosis as the original.
""")
