"""Write the two Kaggle notebooks for the tuberculosis project (run from model/):

    python notebooks/_make_tb_notebooks.py

tb_prepare_classical_kaggle.ipynb  CPU only (no GPU quota): trace tests, clean, split, classical
tb_train_gpu_kaggle.ipynb          T4 GPU: YOLO classifier on the NLM benchmark (only if A's trace test passed)

Kept as a script so the notebooks stay in sync and never contain outputs.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent

SETUP = r'''# Where the dsip-lab code comes from: a Kaggle dataset input (if attached), else GitHub.
REPO_URL = "https://github.com/nathanieljusticemensah/dsip-lab.git"
BRANCH = "feat/tuberculosis"
CODE_INPUT = "/kaggle/input/dsip-lab-code"   # optional: the repo uploaded as a Kaggle dataset

import os, subprocess, sys, shutil, json, time
WORK = "/tmp/dsip-lab"   # NOT /kaggle/working: only results should be saved as output
if os.path.isdir(CODE_INPUT):
    shutil.copytree(CODE_INPUT, WORK, dirs_exist_ok=True)
elif not os.path.isdir(WORK):
    subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO_URL, WORK], check=True)
os.chdir(f"{WORK}/model")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", ".[tb]"], check=True)
print(subprocess.run(["git", "log", "--oneline", "-1"], capture_output=True, text=True).stdout or "(code from dataset input)")

def sh(cmd):
    """Run a shell command, show its output, stop the notebook if it fails."""
    print(f"$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True)
    if r.returncode:
        raise RuntimeError(f"Command failed ({r.returncode}): {cmd}")'''


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    src = text.strip("\n").splitlines(keepends=True)
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}


def notebook(cells: list[dict]) -> dict:
    for i, c in enumerate(cells):
        c["id"] = str(i)  # numbered like nbstripout does, so regenerating gives no diff
    return {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


PREPARE = [
    md("""
# DSIP Lab, tuberculosis (A): check the data, prepare it, train the classical models (CPU)

Runs on **CPU only**, so it uses none of your GPU quota. Its output (prepared images, the
processing-trace tests and the classical results) is the input of notebook B (YOLO on the T4).

* **Benchmark:** the original NLM release (`configs/tb_nlm.yaml`): trained on Shenzhen, tested
  on Montgomery, a hospital never trained on. Shenzhen's label stays partly readable from how its
  files were made, even after lung crop + equalisation, so the external Montgomery score is the
  headline. Montgomery's prepared images must pass `dsip trace-test` (label NOT readable from
  file-processing traces), or this notebook stops and notebook B refuses to train.
* **Shortcut demonstration:** the Kaggle TB database (`configs/tb_cxr.yaml`) fails that test;
  its classical scores are kept only to show how inflated such numbers are.

Settings: Accelerator **None**, Internet **on**. Inputs: `raddar/tuberculosis-chest-xrays-shenzhen`,
`raddar/tuberculosis-chest-xrays-montgomery`, `tawsifurrahman/tuberculosis-tb-chest-xray-dataset`.

Educational use only, not for clinical diagnosis.
"""),
    code(r'''
# Fail fast: find every input before installing anything
import glob, os
def find(pattern, what):
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    assert hits, f"{what} is not attached as an input"
    return os.path.dirname(hits[0])
SHENZHEN = find("CHNCXR_0001_0.png", "raddar/tuberculosis-chest-xrays-shenzhen")
MONTGOMERY = find("MCUCXR_0001_0.png", "raddar/tuberculosis-chest-xrays-montgomery")
DB = find("TB_Chest_Radiography_Database/Normal.metadata.xlsx", "tawsifurrahman/tuberculosis-tb-chest-xray-dataset")
for name, d, n in (("Shenzhen", SHENZHEN, 662), ("Montgomery", MONTGOMERY, 138)):
    k = len(glob.glob(f"{d}/*_[01].png"))
    print(f"{name}: {k} X-rays in {d}")
    assert k == n, f"Expected {n} {name} X-rays, found {k}"
print("Kaggle TB database:", DB)
'''),
    code(SETUP),
    md("## 1. Benchmark data: clean the original NLM X-rays and test the RAW files (Shenzhen is expected to fail)"),
    code(r'''
sh(f'dsip convert-nlm --src "{SHENZHEN}" "{MONTGOMERY}" --out data/raw/nlm_clean')
subprocess.run("dsip trace-test data/raw/nlm_clean", shell=True)   # raw files: for the report, not a gate
'''),
    md("## 2. Shortcut demonstration: the Kaggle TB database (expected to FAIL the trace test)"),
    code(r'''
sh(f'dsip convert-tb --src "{DB}" --out data/raw/tb_clean')
subprocess.run("dsip trace-test data/raw/tb_clean", shell=True)   # no --strict: failing is the point
'''),
    md("## 3. Split (Montgomery = external test set) and preprocess, then THE GATE: the test hospital's images must be free of processing traces"),
    code(r'''
for c in ("tb_nlm", "tb_cxr"):
    sh(f"dsip prepare -c configs/{c}.yaml --workers 4")
sh("dsip trace-test data/prepared/tb_nlm --strict --require montgomery")   # stops here if the headline test set carries a shortcut
'''),
    md("## 4. Classical models (lung-field features + SVM / Random Forest) and the per-source reports"),
    code(r'''
for c in ("tb_nlm", "tb_cxr"):
    sh(f"dsip classical -c configs/{c}.yaml --workers 4")
    for run in sorted(glob.glob(f"runs/{c}/classical_*")):
        sh(f"dsip tb-report {run}")
'''),
    md("## 5. Save: prepared benchmark data (for notebook B), trace tests, classical results"),
    code(r'''
OUT = "/kaggle/working"
shutil.copytree("data/prepared/tb_nlm", f"{OUT}/prepared/tb_nlm", dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("features_*.npz"))
for d in ("nlm_clean", "tb_clean"):
    os.makedirs(f"{OUT}/checks/{d}", exist_ok=True)
    for f in ("trace_test.json", "convert_summary.json", "sources.csv"):
        shutil.copy(f"data/raw/{d}/{f}", f"{OUT}/checks/{d}/{f}")
shutil.copytree("runs", f"{OUT}/runs", dirs_exist_ok=True)
print(subprocess.run(["du", "-sh", OUT], capture_output=True, text=True).stdout)
'''),
]

TRAIN = [
    md("""
# DSIP Lab, tuberculosis (B): train the YOLO classifier on the T4

Input: the output of notebook A. Settings: Accelerator **GPU T4**, Internet **on**.

GPU time is spent only on training:
1. checks run first, before anything is installed: T4 present, notebook A's data complete,
   and its processing-trace test PASSED on the external test hospital (Montgomery);
2. a 1-epoch trial catches errors and measures the speed;
3. the real run has early stopping (`patience`) and a hard ceiling (`max_minutes`);
4. only `best.pt` is kept.

Educational use only, not for clinical diagnosis.
"""),
    code(r'''
# Fail fast, before installing anything: GPU, input data, the shortcut test
import csv, glob, json, os, subprocess
smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
print(smi.stdout or smi.stderr)
assert smi.returncode == 0 and "T4" in smi.stdout, "No T4 GPU: set Accelerator to GPU T4 before running (this run would be wasted)"
found = glob.glob("/kaggle/input/**/prepared/tb_nlm/manifest.csv", recursive=True)
assert found, "Notebook A's output is not attached: add dsip-tb-prepare-classical as input"
IN = found[0].rsplit("/prepared/", 1)[0]
trace = json.load(open(f"{IN}/prepared/tb_nlm/trace_test.json"))
assert trace["passed"] and trace.get("required") == ["montgomery"], f"The external test set failed the processing-trace test: {trace}"
rows = list(csv.DictReader(open(found[0])))
missing = [r["file"] for r in rows if not os.path.exists(f"{IN}/prepared/tb_nlm/{r['file']}")]
assert not missing, f"{len(missing)} prepared images missing, e.g. {missing[:2]}"
print(f"Input: {IN}; {len(rows)} prepared images; Montgomery trace AUC {trace['max_auc']:.3f} (passed)")
'''),
    code(SETUP),
    code(r'''
import torch
assert torch.cuda.is_available(), "PyTorch can't see the GPU"
print(torch.__version__, torch.cuda.get_device_name(0))
# the prepared images go to local disk (Ultralytics writes small cache files next to them)
shutil.copytree(f"{IN}/prepared/tb_nlm", "data/prepared/tb_nlm", dirs_exist_ok=True)
'''),
    md("## 1. Trial: 1 epoch (catches errors, measures speed)"),
    code(r'''
t = time.time()
sh("dsip train -c configs/tb_nlm.yaml --device 0 --epochs 1 --name trial --no-eval")
trial_s = time.time() - t
shutil.rmtree("runs/tb_nlm/trial", ignore_errors=True)
print(f"Trial epoch incl. start-up: {trial_s:.0f} s; 40 epochs would be at most ~{40 * trial_s / 60:.0f} min, "
      "the config's ceiling is 15 min and early stopping usually ends it sooner.")
'''),
    md("## 2. Train on Shenzhen (evaluates on the test split at the end), then the per-hospital report: montgomery = external, the headline"),
    code(r'''
t = time.time()
sh("dsip train -c configs/tb_nlm.yaml --device 0 --name yolo")
print(f"Training + evaluation: {(time.time() - t) / 60:.1f} min")
sh("dsip tb-report runs/tb_nlm/yolo")
'''),
    md("## 3. Save the run (best weights, plots, metrics, per-hospital report)"),
    code(r'''
OUT = "/kaggle/working/runs/tb_nlm/yolo"
shutil.copytree("runs/tb_nlm/yolo", OUT, dirs_exist_ok=True, ignore=shutil.ignore_patterns("last.pt", "epoch*.pt"))
print(subprocess.run(["du", "-sh", OUT], capture_output=True, text=True).stdout)
print(json.dumps(json.load(open(f"{OUT}/eval_test/source_report.json"))["by_source"], indent=1))
'''),
]


if __name__ == "__main__":
    for name, cells in (("tb_prepare_classical_kaggle.ipynb", PREPARE), ("tb_train_gpu_kaggle.ipynb", TRAIN)):
        # same layout as nbformat / nbstripout, so the pre-commit hook leaves the files alone
        text = json.dumps(notebook(cells), indent=1, sort_keys=True, ensure_ascii=False) + "\n"
        (HERE / name).write_text(text, encoding="utf-8")
        print("wrote", HERE / name)
