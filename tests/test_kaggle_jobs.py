import json

from ecgimg import kaggle_jobs


def test_write_kernel_metadata(tmp_path):
    path = kaggle_jobs.write_kernel_metadata(
        tmp_path, slug="ecg-render", title="ECG render", code_file="render.ipynb",
        gpu=False, internet=True, dataset_sources=["physionet/ptbxl-electrocardiography-database"],
        competition_sources=["physionet-ecg-image-digitization"], kernel_sources=[],
    )
    meta = json.loads(path.read_text())
    assert path.name == "kernel-metadata.json"
    assert meta["id"] == "aasthachauhan8979/ecg-render"
    assert meta["enable_gpu"] is False
    assert meta["enable_internet"] is True
    assert meta["competition_sources"] == ["physionet-ecg-image-digitization"]
    assert meta["language"] == "python"
    assert meta["kernel_type"] == "notebook"
    assert meta["code_file"] == "render.ipynb"


def test_build_code_dataset_copies_package(tmp_path):
    out = kaggle_jobs.build_code_dataset(tmp_path / "ds")
    assert (out / "ecgimg" / "__init__.py").exists()
    assert (out / "ecgimg" / "kaggle_jobs.py").exists()
    meta = json.loads((out / "dataset-metadata.json").read_text())
    assert meta["id"] == "aasthachauhan8979/ecgimg-code"
    assert not list(out.rglob("__pycache__"))


def test_write_kernel_metadata_script_type(tmp_path):
    path = kaggle_jobs.write_kernel_metadata(
        tmp_path, slug="x", title="x", code_file="job.py", gpu=True, internet=False,
        dataset_sources=[], competition_sources=[], kernel_sources=[], kernel_type="script")
    meta = json.loads(path.read_text())
    assert meta["kernel_type"] == "script" and meta["enable_gpu"] is True and meta["enable_internet"] is False
