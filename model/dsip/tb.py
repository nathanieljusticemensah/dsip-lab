"""Tuberculosis chest X-rays: clean up the Kaggle "TB Chest Radiography Database" and report
results per image source.

The database mixes three sources, and two of them hold only one class:

    source    normal   TB     where
    rsna       3094     0     RSNA pneumonia challenge (USA)
    belarus       0   306     Belarus TB portal
    nlm         406   394     NLM Montgomery (USA) + Shenzhen (China)

A model can therefore score well by recognising the SOURCE instead of the disease. Worse, 392
of the 700 TB files are slightly tinted RGB while no normal file is, so "tinted -> TB" is a
free shortcut. ``convert`` removes what it can:

* every image is saved as true one-channel greyscale (no tint left);
* exact and near-duplicate images (same pixels, or 64x64 thumbnails correlated >= 0.98,
  e.g. the same patient scanned twice) are reduced to one image per group, so copies cannot
  sit in both train and test;
* images are written as ``<out>/<source>/<label>/<file>.png``, so ``prepare`` with
  ``data.stratify_level: 1`` splits every source/label pair in the same proportions.

``source_report`` then scores a trained model on each source separately. Within ``nlm`` both
classes come from the same hospitals, so the source cannot give the answer away: that is the
honest headline number. The score on all test images is shown next to it for comparison.

    dsip convert-tb --src data/raw/tb_kaggle_database/TB_Chest_Radiography_Database
    dsip prepare   -c configs/tb_cxr.yaml
    dsip classical -c configs/tb_cxr.yaml
    dsip tb-report runs/tb_cxr/<run>
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

SOURCES = {
    "https://www.kaggle.com/c/rsna-pneumonia-detection-challenge/data": "rsna",
    "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4256233/": "nlm",
    "http://tuberculosis.by/": "belarus",
}
CLASSES = {"Normal": "normal", "Tuberculosis": "tuberculosis"}
NEAR_DUPLICATE_CORR = 0.98
THUMB = 64


def read_metadata(xlsx: str | Path) -> list[dict]:
    """Rows of a ``<class>.metadata.xlsx`` file as dicts (FILE NAME, FORMAT, SIZE, URL)."""
    try:
        from openpyxl import load_workbook
    except ImportError as e:
        raise ImportError('Reading the TB metadata needs openpyxl: pip install -e ".[tb]"') from e
    ws = load_workbook(xlsx, read_only=True).active
    rows = ws.iter_rows(values_only=True)
    header = [str(h).strip() for h in next(rows)]
    return [dict(zip(header, r)) for r in rows if r and r[0] is not None]


def _thumb(gray: np.ndarray) -> np.ndarray:
    t = cv2.resize(gray, (THUMB, THUMB), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    t -= t.mean()
    return t / (np.linalg.norm(t) + 1e-6)


def duplicate_groups(grays: list[np.ndarray], corr: float = NEAR_DUPLICATE_CORR) -> list[int]:
    """Group id per image: images with identical pixels or thumbnail correlation >= ``corr``
    share a group (transitively). The group id is the index of the group's first image."""
    n = len(grays)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    first: dict[str, int] = {}
    for i, g in enumerate(grays):
        h = hashlib.md5(g.tobytes() + str(g.shape).encode()).hexdigest()
        if h in first:
            union(first[h], i)
        else:
            first[h] = i
    if n > 1:
        T = np.stack([_thumb(g) for g in grays])
        for i in range(n - 1):
            for j in np.nonzero(T[i + 1 :] @ T[i] >= corr)[0]:
                union(i, i + 1 + int(j))
    return [find(i) for i in range(n)]


def convert(
    src: str | Path,
    out: str | Path = "data/raw/tb_clean",
    corr: float = NEAR_DUPLICATE_CORR,
    overwrite: bool = False,
) -> dict:
    """Clean the Kaggle TB database into ``<out>/<source>/<label>/*.png`` (one-channel grey)."""
    src, out = Path(src), Path(out)
    if src.resolve() == out.resolve() or src.resolve() in out.resolve().parents or out.resolve() in src.resolve().parents:
        raise ValueError(f"{src} and {out} overlap: write the cleaned images somewhere else")
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out} already exists. Use --overwrite to rebuild it.")
        shutil.rmtree(out)

    records = []
    for folder, label in CLASSES.items():
        meta = src / f"{folder}.metadata.xlsx"
        if not meta.exists():
            raise FileNotFoundError(
                f"{meta} not found. Point --src at the unzipped TB_Chest_Radiography_Database folder."
            )
        for row in read_metadata(meta):
            url = str(row.get("URL", "")).strip()
            if url not in SOURCES:
                raise ValueError(f"Unknown source URL '{url}' for {row.get('FILE NAME')} in {meta}")
            path = src / folder / f"{row['FILE NAME']}.png"
            records.append({"file": path.name, "path": path, "label": label, "source": SOURCES[url]})

    grays, missing = [], []
    for r in records:
        g = cv2.imread(str(r["path"]), cv2.IMREAD_GRAYSCALE)  # tinted RGB -> true grey
        if g is None:
            missing.append(r["file"])
        grays.append(g)
    if missing:
        raise FileNotFoundError(f"{len(missing)} images listed in the metadata are missing, e.g. {missing[:3]}")

    groups = duplicate_groups(grays, corr)
    members = defaultdict(list)
    for i, gid in enumerate(groups):
        members[gid].append(i)

    kept = Counter()
    dropped_dup, dropped_conflict = 0, 0
    rows = []
    for gid, idx in sorted(members.items()):
        labels = {records[i]["label"] for i in idx}
        for k, i in enumerate(idx):
            r = records[i]
            if len(labels) > 1:
                status = "dropped: duplicate with a different label"
                dropped_conflict += 1
            elif k > 0:
                status = f"dropped: duplicate of {records[idx[0]]['file']}"
                dropped_dup += 1
            else:
                status = "kept"
                dst = out / r["source"] / r["label"] / r["file"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(dst), grays[i]):
                    raise OSError(f"Could not write {dst}")
                kept[(r["source"], r["label"])] += 1
            rows.append({"file": r["file"], "label": r["label"], "source": r["source"], "group": records[gid]["file"], "status": status})

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {
        "kept": {f"{s}/{lab}": n for (s, lab), n in sorted(kept.items())},
        "kept_total": sum(kept.values()),
        "dropped_duplicates": dropped_dup,
        "dropped_label_conflicts": dropped_conflict,
        "near_duplicate_corr": corr,
    }
    (out / "convert_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Kept {summary['kept_total']} images: {summary['kept']}")
    print(f"Dropped {dropped_dup} duplicates" + (f" and {dropped_conflict} images whose duplicates had another label" if dropped_conflict else ""))
    print(f"Saved to {out} (one-channel greyscale)")
    return summary


# ------------------------------------------------------------------ per-source report


def _source_of(manifest: Path, level: int) -> dict[str, str]:
    """Prepared file (split/label/name) -> its source folder, read from prepare's manifest."""
    out = {}
    with open(manifest, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            parts = Path(r["source"]).parts
            out[r["file"]] = parts[-2 - level] if len(parts) >= 2 + level else ""
    return out


def source_report(run_dir: str | Path, split_dir: str = "eval_test", level: int = 1) -> dict:
    """Metrics of a run's test predictions, overall and per image source.

    ``level`` is the folder level of the source above the class folder (1 for convert's
    ``<source>/<label>/`` layout). Writes ``source_report.json`` next to the predictions."""
    from sklearn.metrics import roc_auc_score

    from dsip.config import RUN_CONFIG_NAME, load_config

    run_dir = Path(run_dir)
    ev = run_dir / split_dir
    preds = ev / "predictions.csv"
    if not preds.exists():
        raise FileNotFoundError(f"{preds} not found: evaluate the run first")
    cfg = load_config(run_dir / RUN_CONFIG_NAME)
    sources = _source_of(cfg.output / "manifest.csv", level)
    metrics = json.loads((ev / "metrics.json").read_text(encoding="utf-8"))
    thr = float(metrics.get("at_threshold", {}).get("threshold", 0.5))
    pos = cfg.positive_class

    by: dict[str, list[tuple[int, float]]] = defaultdict(list)
    unknown = 0
    with open(preds, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = "/".join(Path(r["file"]).parts[-3:])
            s = sources.get(key)
            if s is None:
                unknown += 1
                continue
            item = (int(r["true"] == pos), float(r[f"p_{pos}"]))
            by[s].append(item)
            by["all"].append(item)
    if unknown:
        raise ValueError(f"{unknown} predictions are not in {cfg.output / 'manifest.csv'}: was the data prepared again after training?")

    report = {"threshold": thr, "positive_class": pos, "by_source": {}}
    for s in ["all", *sorted(k for k in by if k != "all")]:
        y = np.array([t for t, _ in by[s]])
        p = np.array([q for _, q in by[s]])
        called = p >= thr
        entry = {
            "n": len(y),
            "n_positive": int(y.sum()),
            "sensitivity": float((called & (y == 1)).sum() / max(1, (y == 1).sum())) if y.any() else None,
            "specificity": float((~called & (y == 0)).sum() / max(1, (y == 0).sum())) if (y == 0).any() else None,
            "roc_auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None,
        }
        report["by_source"][s] = entry
    (ev / "source_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"{'source':10} {'images':>7} {'TB':>5} {'AUC':>7} {'sens':>7} {'spec':>7}   (cut-off {thr:.3f})")
    for s, e in report["by_source"].items():
        def fmt(v):
            return f"{v:7.3f}" if v is not None else "      -"

        print(f"{s:10} {e['n']:7d} {e['n_positive']:5d} {fmt(e['roc_auc'])} {fmt(e['sensitivity'])} {fmt(e['specificity'])}")
    print("Single-class sources (rsna: only normal, belarus: only TB) have no AUC. Report the nlm row as the headline.")
    return report
