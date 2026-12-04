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

``source_report`` then scores a trained model on each source separately.

That is NOT enough for this database. Even within ``nlm``, the normal and TB files were
produced differently (pure black in normals, clipped white in TB images): ``trace_test``
predicts the label from such processing traces alone with AUC ~0.96, without looking at the
lungs. So use the Kaggle TB database only to SHOW shortcut learning, and benchmark on the
original NLM release (``convert_nlm``), where each hospital's normal and TB images were made
the same way. ``trace_test`` checks that before any training.

    dsip convert-nlm --src <shenzhen images> <montgomery images>    # honest benchmark
    dsip trace-test data/raw/nlm_clean                              # must pass
    dsip prepare   -c configs/tb_nlm.yaml
    dsip classical -c configs/tb_nlm.yaml
    dsip tb-report runs/tb_nlm/<run>

    dsip convert-tb --src data/raw/tb_kaggle_database/TB_Chest_Radiography_Database
    dsip trace-test data/raw/tb_clean                               # fails: the shortcut
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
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


def _prepare_out(srcs: list[Path], out: Path, overwrite: bool) -> None:
    for src in srcs:
        a, b = src.resolve(), out.resolve()
        if a == b or a in b.parents or b in a.parents:
            raise ValueError(f"{src} and {out} overlap: write the cleaned images somewhere else")
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out} already exists. Use --overwrite to rebuild it.")
        shutil.rmtree(out)


def load_gray8(path: str | Path, max_side: int | None = None) -> np.ndarray | None:
    """Read any PNG (grey, RGB, tinted, 16-bit) as one-channel 8-bit grey, optionally shrunk
    so its longest side is at most ``max_side``."""
    g = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    if g.dtype != np.uint8:
        g = cv2.normalize(g.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if max_side and max(g.shape) > max_side:
        f = max_side / max(g.shape)
        g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return g


def _write_clean(records: list[dict], out: Path, corr: float, max_side: int | None) -> dict:
    """Load, de-duplicate and write ``records`` (file, path, label, source) as
    ``<out>/<source>/<label>/<file>`` one-channel grey PNGs, with sources.csv and a summary."""
    grays, missing = [], []
    for r in records:
        g = load_gray8(r["path"], max_side)  # tinted RGB -> true grey
        if g is None:
            missing.append(r["file"])
        grays.append(g)
    if missing:
        raise FileNotFoundError(f"{len(missing)} images could not be read, e.g. {missing[:3]}")

    members = defaultdict(list)
    for i, gid in enumerate(duplicate_groups(grays, corr)):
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
                dst = out / r["source"] / r["label"] / (Path(r["file"]).stem + ".png")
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
        "max_side": max_side,
    }
    (out / "convert_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Kept {summary['kept_total']} images: {summary['kept']}")
    print(f"Dropped {dropped_dup} duplicates" + (f" and {dropped_conflict} images whose duplicates had another label" if dropped_conflict else ""))
    print(f"Saved to {out} (one-channel greyscale)")
    return summary


def convert(
    src: str | Path,
    out: str | Path = "data/raw/tb_clean",
    corr: float = NEAR_DUPLICATE_CORR,
    overwrite: bool = False,
) -> dict:
    """Clean the Kaggle TB database into ``<out>/<source>/<label>/*.png`` (one-channel grey)."""
    src, out = Path(src), Path(out)
    _prepare_out([src], out, overwrite)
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
    return _write_clean(records, out, corr, max_side=None)


# Original NLM release: CHNCXR_0001_0.png = Shenzhen, patient 1, label 0 (normal) / 1 (TB)
NLM_PREFIXES = {"CHNCXR": "shenzhen", "MCUCXR": "montgomery"}
NLM_LABELS = {"0": "normal", "1": "tuberculosis"}
NLM_NAME = re.compile(r"^(CHNCXR|MCUCXR)_(\d+)_([01])\.png$", re.IGNORECASE)


def convert_nlm(
    srcs: list[str | Path],
    out: str | Path = "data/raw/nlm_clean",
    max_side: int = 1024,
    corr: float = NEAR_DUPLICATE_CORR,
    overwrite: bool = False,
) -> dict:
    """Clean the ORIGINAL NLM Shenzhen / Montgomery releases (label in the file name) into
    ``<out>/<hospital>/<label>/*.png``: one-channel 8-bit grey, longest side ``max_side``,
    duplicates removed. Within each hospital, normal and TB images were produced the same way,
    unlike in the Kaggle TB database (check it with ``trace_test``)."""
    srcs = [Path(s) for s in srcs]
    out = Path(out)
    _prepare_out(srcs, out, overwrite)
    records, skipped = [], 0
    for src in srcs:
        if not src.is_dir():
            raise FileNotFoundError(f"{src} is not a folder")
        for p in sorted(src.rglob("*.png")):
            m = NLM_NAME.match(p.name)
            if not m:
                skipped += 1  # masks, thumbnails, anything not named like an NLM X-ray
                continue
            records.append({"file": p.name, "path": p, "label": NLM_LABELS[m.group(3)], "source": NLM_PREFIXES[m.group(1).upper()]})
    if not records:
        raise FileNotFoundError(f"No CHNCXR_*_[01].png / MCUCXR_*_[01].png images under {', '.join(map(str, srcs))}")
    names = Counter(r["file"].upper() for r in records)
    twice = [n for n, k in names.items() if k > 1]
    if twice:
        raise ValueError(f"{len(twice)} file names appear more than once (same folder given twice?), e.g. {twice[:3]}")
    if skipped:
        print(f"Skipped {skipped} PNG files that are not named like NLM X-rays (e.g. lung masks)")
    return _write_clean(records, out, corr, max_side)


# ------------------------------------------------------------------ processing-trace test

TRACE_NAMES = ["min", "max", "frac_black", "frac_white", "frac_le5", "frac_ge250"]
TRACE_LIMIT = 0.70


def processing_traces(gray: np.ndarray) -> list[float]:
    """How an image file was clipped and saved, not what it shows: the extreme grey values and
    the share of pure / near black and white pixels.

    Histogram-shape measures (number of grey levels used, gaps) are left out on purpose: they
    also change with the anatomy (an opacity adds new grey levels), so they could flag real
    disease as a "trace". On the Kaggle TB database these six alone reach the same AUC (0.91)
    as with the histogram measures added."""
    return [
        float(gray.min()), float(gray.max()),
        float((gray == 0).mean()), float((gray == 255).mean()),
        float((gray <= 5).mean()), float((gray >= 250).mean()),
    ]  # fmt: skip


def trace_test(
    root: str | Path, level: int = 1, limit: float = TRACE_LIMIT, folds: int = 5, seed: int = 0, require: list[str] | None = None
) -> dict:
    """Can the label be predicted from processing traces ALONE, within each source?

    ``root`` is a ``<source>/<label>/*.png`` folder (convert / convert_nlm output) or a
    ``dsip prepare`` output (read through its manifest.csv: tests what the model sees). For every
    source that holds both classes, a logistic regression on ``processing_traces`` is
    cross-validated. An AUC near 0.5 means the classes were produced the same way; a high AUC
    means a model can tell them apart without looking at the lungs (a shortcut). ``passed`` is
    False if any source reaches ``limit``; with ``require``, only those sources count (e.g. the
    hospital held out as the external test set: the score reported is the one that must be free of
    shortcuts), and they must all have been tested. Writes ``trace_test.json`` into ``root``."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    root = Path(root)
    by: dict[str, list[tuple[list[float], str]]] = defaultdict(list)
    manifest = root / "manifest.csv"
    if manifest.exists():
        # a `dsip prepare` output: test what the MODEL sees, source read from the manifest
        seen = set()
        with open(manifest, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["file"] in seen:
                    continue  # oversampled copies
                seen.add(r["file"])
                parts = Path(r["source"]).parts
                source = parts[-2 - level] if len(parts) >= 2 + level else ""
                by[source].append((processing_traces(load_gray8(root / r["file"])), r["label"]))
    else:
        for p in sorted(root.rglob("*.png")):
            parts = p.relative_to(root).parts
            if len(parts) < 2 + level:  # <source>/.../<label>/<file>
                continue
            label, source = parts[-2], parts[-2 - level]
            by[source].append((processing_traces(load_gray8(p)), label))
    if not by:
        raise FileNotFoundError(f"No <source>/<label>/*.png images under {root}")
    report = {"limit": limit, "features": TRACE_NAMES, "by_source": {}}
    for source, items in sorted(by.items()):
        labels = sorted({lab for _, lab in items})
        entry = {"n": len(items), "classes": labels}
        if len(labels) == 2:
            X = np.array([f for f, _ in items])
            y = np.array([lab == labels[1] for _, lab in items])
            k = min(folds, int(min(y.sum(), (~y).sum())))
            if k >= 2:
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
                cv = StratifiedKFold(k, shuffle=True, random_state=seed)
                entry["auc"] = float(cross_val_score(clf, X, y, cv=cv, scoring="roc_auc").mean())
        report["by_source"][source] = entry
    judged = report["by_source"]
    if require:
        untested = [s for s in require if "auc" not in judged.get(s, {})]
        if untested:
            raise ValueError(f"--require {untested}: not tested (unknown source or one class only); sources: {sorted(judged)}")
        judged = {s: judged[s] for s in require}
        report["required"] = list(require)
    aucs = [e["auc"] for e in judged.values() if "auc" in e]
    report["max_auc"] = max(aucs) if aucs else None
    report["passed"] = bool(aucs) and max(aucs) < limit
    (root / "trace_test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for source, e in report["by_source"].items():
        auc = f"{e['auc']:.3f}" if "auc" in e else "  -  (one class)"
        flag = "  (not judged)" if require and source not in require else ""
        print(f"  {source:12} {e['n']:5d} images  label from processing traces alone: AUC {auc}{flag}")
    scope = f" in {', '.join(require)}" if require else ""
    verdict = f"PASSED: no processing shortcut found{scope}" if report["passed"] else (
        f"FAILED: the label can be read from how the files were made{scope} (AUC >= {limit}). "
        "Scores on this data would be inflated." if aucs else "NO TEST: no source holds both classes"
    )
    print(verdict)
    return report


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
    print("Sources with one class only have no AUC. Check `dsip trace-test` on the data before trusting any row.")
    return report
