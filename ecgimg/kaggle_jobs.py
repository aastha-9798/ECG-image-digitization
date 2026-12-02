"""Push Kaggle notebooks, check their status, pull their outputs, and publish this package as a dataset.

CLI:
    python -m ecgimg.kaggle_jobs push kaggle/render
    python -m ecgimg.kaggle_jobs status ecg-render
    python -m ecgimg.kaggle_jobs pull ecg-render --out outputs/render
    python -m ecgimg.kaggle_jobs publish-code
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

USER = "aasthachauhan8979"
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXE = r"D:\ECG Image Digitization\.venv\Scripts\kaggle.exe"
CODE_SLUG = "ecgimg-code"


def kaggle_exe() -> str:
    return os.environ.get("KAGGLE_EXE", DEFAULT_EXE)


def write_kernel_metadata(folder: Path, slug: str, title: str, code_file: str, gpu: bool, internet: bool,
                          dataset_sources: list[str], competition_sources: list[str],
                          kernel_sources: list[str], kernel_type: str = "notebook") -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": f"{USER}/{slug}",
        "title": title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": kernel_type,
        "is_private": True,
        "enable_gpu": gpu,
        "enable_internet": internet,
        "dataset_sources": dataset_sources,
        "competition_sources": competition_sources,
        "kernel_sources": kernel_sources,
    }
    path = folder / "kernel-metadata.json"
    path.write_text(json.dumps(meta, indent=2))
    return path


def build_code_dataset(out_dir: Path, slug: str = CODE_SLUG) -> Path:
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(ROOT / "ecgimg", out_dir / "ecgimg",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    meta = {"title": "ecgimg code", "id": f"{USER}/{slug}", "licenses": [{"name": "CC0-1.0"}]}
    (out_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    return out_dir


def _run(args: list[str]) -> int:
    proc = subprocess.run([kaggle_exe(), *args], capture_output=True, text=True)
    out = (proc.stdout + proc.stderr).strip()
    if out:
        print(out)
    return proc.returncode


def _slug(arg: str) -> str:
    p = Path(arg)
    if (p / "kernel-metadata.json").exists():
        return json.loads((p / "kernel-metadata.json").read_text())["id"]
    return arg if "/" in arg else f"{USER}/{arg}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="kaggle_jobs")
    ap.add_argument("command", choices=["push", "status", "pull", "publish-code"])
    ap.add_argument("target", nargs="?")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.command == "publish-code":
        ds = build_code_dataset(ROOT / "outputs" / "code_dataset")
        exists = _run(["datasets", "status", f"{USER}/{CODE_SLUG}"]) == 0
        if exists:
            return _run(["datasets", "version", "-p", str(ds), "-m", "update", "-r", "zip"])
        return _run(["datasets", "create", "-p", str(ds), "-r", "zip"])
    if not a.target:
        print(f"error: '{a.command}' needs a notebook folder or slug", file=sys.stderr)
        return 2
    if a.command == "push":
        return _run(["kernels", "push", "-p", a.target])
    if a.command == "status":
        return _run(["kernels", "status", _slug(a.target)])
    out = a.out or str(ROOT / "outputs" / _slug(a.target).split("/")[1])
    Path(out).mkdir(parents=True, exist_ok=True)
    return _run(["kernels", "output", _slug(a.target), "-p", out, "-o"])


if __name__ == "__main__":
    sys.exit(main())
