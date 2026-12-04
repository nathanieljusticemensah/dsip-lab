"""Write the two Kaggle notebooks for the tuberculosis project (run from model/):

    python notebooks/_make_tb_notebooks.py

tb_prepare_classical_kaggle.ipynb  CPU only (no GPU quota): clean, split, classical models
tb_train_gpu_kaggle.ipynb          T4 GPU: YOLO classifier on notebook A's prepared data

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
# DSIP Lab, tuberculosis (A): prepare the data and train the classical models (CPU)

Runs on **CPU only**, so it uses none of your GPU quota. Its output (the prepared images and the
classical results) is the input of notebook B, which trains YOLO on the T4.

Settings: Accelerator **None**, Internet **on**. Input: the Kaggle dataset
`tawsifurrahman/tuberculosis-tb-chest-xray-dataset`.

Educational use only, not for clinical diagnosis.
"""),
    code(r'''
# Fail fast: check the input before installing anything
import glob, os
found = glob.glob("/kaggle/input/**/TB_Chest_Radiography_Database", recursive=True)
assert found, "Dataset not attached: add tawsifurrahman/tuberculosis-tb-chest-xray-dataset as input"
DB = found[0]
print("Dataset:", DB)
for f in ("Normal.metadata.xlsx", "Tuberculosis.metadata.xlsx"):
    assert os.path.exists(f"{DB}/{f}"), f"{f} missing from the dataset"
n_normal, n_tb = len(os.listdir(f"{DB}/Normal")), len(os.listdir(f"{DB}/Tuberculosis"))
print(f"Normal: {n_normal}, Tuberculosis: {n_tb}")
assert (n_normal, n_tb) == (3500, 700), "Unexpected image counts: is this the right dataset version?"
'''),
    code(SETUP),
    md("## 1. Clean: true greyscale, remove duplicates, sort by source"),
    code(r'''
sh(f'dsip convert-tb --src "{DB}" --out data/raw/tb_clean')
s = json.load(open("data/raw/tb_clean/convert_summary.json"))
assert s["kept_total"] > 4000 and s["dropped_label_conflicts"] == 0, s
'''),
    md("## 2. Split each source and class the same way, and preprocess once (greyscale, CLAHE, 256 px)"),
    code(r'''
import csv
for c in ("tb_cxr", "tb_cxr_nlm_only"):
    sh(f"dsip prepare -c configs/{c}.yaml --workers 4")

def nlm(name):
    out = {}
    for r in csv.DictReader(open(f"data/prepared/{name}/manifest.csv")):
        if "/nlm/" in r["source"]:
            out.setdefault(r["split"], set()).add(r["source"])
    return out
a, b = nlm("tb_cxr"), nlm("tb_cxr_nlm_only")
assert a == b, "The two configs must have the same nlm images in every split"
print({k: len(v) for k, v in a.items()}, "nlm images per split, identical in both configs")
'''),
    md("## 3. Classical models (lung-field features + SVM / Random Forest), and the per-source report"),
    code(r'''
import glob
for c in ("tb_cxr", "tb_cxr_nlm_only"):
    sh(f"dsip classical -c configs/{c}.yaml --workers 4")
    for run in sorted(glob.glob(f"runs/{c}/classical_*")):
        sh(f"dsip tb-report {run}")
'''),
    md("## 4. Save: prepared data (for notebook B) and the classical results"),
    code(r'''
OUT = "/kaggle/working"
for name in ("tb_cxr", "tb_cxr_nlm_only"):
    shutil.copytree(f"data/prepared/{name}", f"{OUT}/prepared/{name}", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("features_*.npz"))
shutil.copytree("runs", f"{OUT}/runs", dirs_exist_ok=True)
for f in ("sources.csv", "convert_summary.json"):
    shutil.copy(f"data/raw/tb_clean/{f}", f"{OUT}/{f}")
print(subprocess.run(["du", "-sh", OUT], capture_output=True, text=True).stdout)
'''),
]

TRAIN = [
    md("""
# DSIP Lab, tuberculosis (B): train the YOLO classifier on the T4

Input: the output of notebook A (prepared images). Settings: Accelerator **GPU T4**,
Internet **on** (code and YOLO weights).

GPU time is spent only on training:
1. checks that would fail later run first, before anything is installed;
2. a 1-epoch trial on 10% of the data measures the speed and projects the full run;
3. each real run has early stopping (`patience`) and a hard ceiling (`max_minutes`);
4. only `best.pt` is kept.

Educational use only, not for clinical diagnosis.
"""),
    code(r'''
# Fail fast, before installing anything: GPU, input data, counts
import csv, glob, os, subprocess
found = glob.glob("/kaggle/input/**/prepared/tb_cxr/manifest.csv", recursive=True)
assert found, "Notebook A's output is not attached: add dsip-tb-prepare-classical as input"
IN = found[0].rsplit("/prepared/", 1)[0]
print("Input:", IN)
smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
print(smi.stdout or smi.stderr)
assert smi.returncode == 0 and "T4" in smi.stdout, "No T4 GPU: set Accelerator to GPU T4 before running (this run would be wasted)"
for name in ("tb_cxr", "tb_cxr_nlm_only"):
    m = f"{IN}/prepared/{name}/manifest.csv"
    assert os.path.exists(m), f"{m} missing: run notebook A and add its output as input"
    rows = list(csv.DictReader(open(m)))
    missing = [r["file"] for r in rows if not os.path.exists(f"{IN}/prepared/{name}/{r['file']}")]
    assert not missing, f"{len(missing)} prepared images missing in {name}, e.g. {missing[:2]}"
    print(name, len(rows), "prepared images, all present")
'''),
    code(SETUP),
    code(r'''
import torch
assert torch.cuda.is_available(), "PyTorch can't see the GPU"
print(torch.__version__, torch.cuda.get_device_name(0))
# the prepared images go to local disk (Ultralytics writes small cache files next to them)
for name in ("tb_cxr", "tb_cxr_nlm_only"):
    shutil.copytree(f"{IN}/prepared/{name}", f"data/prepared/{name}", dirs_exist_ok=True)
'''),
    md("## 1. Trial: 1 epoch on 10% of the data (catches errors, measures speed)"),
    code(r'''
t = time.time()
sh("dsip train -c configs/tb_cxr.yaml --device 0 --epochs 1 --fraction 0.1 --name trial --no-eval")
trial_s = time.time() - t
shutil.rmtree("runs/tb_cxr/trial", ignore_errors=True)
# a full epoch is ~10x the trial's training part; the trial also includes start-up (weights, caching)
per_epoch_min = trial_s * 10 / 60
print(f"Trial: {trial_s:.0f} s. Rough full epoch: <= {per_epoch_min:.1f} min; "
      f"40 epochs would be <= {40 * per_epoch_min:.0f} min, the config's ceiling is 25 min.")
'''),
    md("## 2. Train on all sources, then on NLM only (the shortcut experiment)"),
    code(r'''
results = {}
for c, minutes in (("tb_cxr", 25), ("tb_cxr_nlm_only", 10)):
    t = time.time()
    sh(f"dsip train -c configs/{c}.yaml --device 0 --name yolo")
    results[c] = round((time.time() - t) / 60, 1)
    sh(f"dsip tb-report runs/{c}/yolo")
print("Minutes per run:", results)
'''),
    md("## 3. Save the runs (best weights, plots, metrics, per-source reports)"),
    code(r'''
OUT = "/kaggle/working/runs"
for c in ("tb_cxr", "tb_cxr_nlm_only"):
    shutil.copytree(f"runs/{c}/yolo", f"{OUT}/{c}/yolo", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("last.pt", "epoch*.pt"))
print(subprocess.run(["du", "-sh", OUT], capture_output=True, text=True).stdout)
for c in ("tb_cxr", "tb_cxr_nlm_only"):
    r = json.load(open(f"{OUT}/{c}/yolo/eval_test/source_report.json"))["by_source"]
    print(c, {s: (v["n"], None if v["roc_auc"] is None else round(v["roc_auc"], 3)) for s, v in r.items()})
'''),
]


if __name__ == "__main__":
    for name, cells in (("tb_prepare_classical_kaggle.ipynb", PREPARE), ("tb_train_gpu_kaggle.ipynb", TRAIN)):
        # same layout as nbformat / nbstripout, so the pre-commit hook leaves the files alone
        text = json.dumps(notebook(cells), indent=1, sort_keys=True, ensure_ascii=False) + "\n"
        (HERE / name).write_text(text, encoding="utf-8")
        print("wrote", HERE / name)
