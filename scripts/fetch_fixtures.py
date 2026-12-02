"""Download a few competition train records into data/fixtures/ for local tests (~100 MB)."""
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "fixtures" / "comp"
COMP = "physionet-ecg-image-digitization"
EXE = str(ROOT / ".venv" / "Scripts" / "kaggle.exe")
VARIANTS = ["0001", "0003", "0004", "0005"]


def get(remote: str) -> None:
    dest = OUT  # the Kaggle CLI recreates the remote folder structure under -p
    dest.mkdir(parents=True, exist_ok=True)
    if (OUT / remote).exists():
        return
    subprocess.run([EXE, "competitions", "download", COMP, "-f", remote, "-p", str(dest), "-q"], check=True)
    for z in dest.rglob("*.zip"):
        with zipfile.ZipFile(z) as f:
            f.extractall(z.parent)
        z.unlink()


def main(n: int = 3) -> None:
    get("train.csv")
    ids = pd.read_csv(OUT / "train.csv")["id"].astype(str).tolist()[:n]
    for i in ids:
        get(f"train/{i}/{i}.csv")
        for v in VARIANTS:
            get(f"train/{i}/{i}-{v}.png")
    print("fixtures:", ids)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
