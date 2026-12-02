"""Write kaggle/eval_<method>/job.py + kernel-metadata.json from the template."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ecgimg.kaggle_jobs import write_kernel_metadata

ROOT = Path(__file__).resolve().parent.parent
tpl = (ROOT / "kaggle/eval/job_template.py").read_text()
records = (ROOT / "kaggle/eval/eval_records.txt").read_text().split()
for method, gpu, kernels in [("classical", False, []), ("unet", True, ["aasthachauhan8979/ecg-train"]),
                              ("unetft", True, ["aasthachauhan8979/ecg-finetune"])]:
    d = ROOT / "kaggle" / f"eval_{method}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "job.py").write_text(tpl.replace("__METHOD__", method).replace("__RECORDS__", " ".join(records)))
    write_kernel_metadata(d, slug=f"ecg-eval-{method}", title=f"ECG eval {method}", code_file="job.py", gpu=gpu,
                          internet=False, dataset_sources=["aasthachauhan8979/ecgimg-code"],
                          competition_sources=["physionet-ecg-image-digitization"], kernel_sources=kernels,
                          kernel_type="script")
print("ok")
