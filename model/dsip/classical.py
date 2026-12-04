"""Classical cell classifier: hand-crafted features (dsip.features) + SVM or Random Forest.

Uses the dataset made by ``dsip prepare``, so it sees exactly the same train / val / test
images (and the same preprocessing filters) as the YOLO classifier. Results are written in
the same format, so ``dsip compare`` puts classical and deep-learning runs side by side.

    dsip prepare   -c configs/malaria_cells.yaml
    dsip classical -c configs/malaria_cells.yaml            # SVM and Random Forest
    dsip train     -c configs/malaria_cells.yaml            # YOLO, for comparison
    dsip compare
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from dsip.config import RUN_CONFIG_NAME, Config, load_config
from dsip.preprocess import IMAGE_EXTENSIONS, load_image

MODELS = ("svm", "rf")
FEATURE_CACHE_VERSION = 2
FEATURE_SETS = ("cell", "cxr")


def feature_set(name: str = "cell"):
    """(extract function, feature names) of a feature set: ``cell`` (single blood cells,
    dsip.features) or ``cxr`` (chest X-rays, dsip.cxr). Chosen with ``classical.features``."""
    if name == "cell":
        from dsip.features import FEATURE_NAMES, extract
    elif name == "cxr":
        from dsip.cxr import FEATURE_NAMES, extract
    else:
        raise ValueError(f"classical.features must be one of {FEATURE_SETS}, got '{name}'")
    return extract, FEATURE_NAMES


def _split_files(cfg: Config, split: str, names: list[str]) -> tuple[list[Path], np.ndarray]:
    d = cfg.output / split
    files, labels = [], []
    for i, n in enumerate(names):
        for f in sorted((d / n).iterdir()) if (d / n).exists() else []:
            if f.suffix.lower() in IMAGE_EXTENSIONS:
                files.append(f)
                labels.append(i)
    return files, np.array(labels, dtype=int)


def _features(files: list[Path], cache: Path, workers: int, fset: str = "cell") -> np.ndarray:
    """Feature matrix for a list of images, cached next to the prepared dataset."""
    from concurrent.futures import ThreadPoolExecutor

    extract, names = feature_set(fset)
    keys = np.array([str(f) for f in files])
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if int(z["version"]) == FEATURE_CACHE_VERSION and str(z["fset"]) == fset and np.array_equal(z["files"], keys):
            return z["X"]
    t = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = []
        for i, row in enumerate(pool.map(lambda f: extract(load_image(f)), files), 1):
            rows.append(row)
            if i % 5000 == 0:
                print(f"  features: {i}/{len(files)}", flush=True)
    X = np.stack(rows) if rows else np.zeros((0, len(names)), np.float32)
    np.savez(cache, X=X, files=keys, version=FEATURE_CACHE_VERSION, fset=fset)
    print(f"  {len(files)} images -> {X.shape[1]} features each ({time.time() - t:.0f}s)")
    return X


def _jitter_features(files: list[Path], cache: Path, workers: int, copies: int, seed: int) -> np.ndarray:
    """Features of ``copies`` colour-jittered versions of every image (dsip.stain.colour_jitter),
    cached like ``_features``. Rows are ordered copy by copy: all images of copy 0, then copy 1."""
    from concurrent.futures import ThreadPoolExecutor

    from dsip.stain import colour_jitter

    extract, names = feature_set("cell")
    keys = np.array([str(f) for f in files])
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if int(z["version"]) == FEATURE_CACHE_VERSION and np.array_equal(z["files"], keys) and int(z["seed"]) == seed and ("fset" in z and str(z["fset"]) == "cell"):
            return z["X"]
    t = time.time()

    def one(job: tuple[int, int]) -> np.ndarray:
        copy, i = job
        rng = np.random.default_rng([seed, copy, i])
        return extract(colour_jitter(load_image(files[i]), rng))

    jobs = [(c, i) for c in range(copies) for i in range(len(files))]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, jobs))
    X = np.stack(rows) if rows else np.zeros((0, len(names)), np.float32)
    np.savez(cache, X=X, files=keys, seed=seed, version=FEATURE_CACHE_VERSION, fset="cell")
    print(f"  {copies} colour-jittered copies of {len(files)} images ({time.time() - t:.0f}s)")
    return X


def _scores(model, X: np.ndarray, n_classes: int) -> np.ndarray:
    """Class scores in [0, 1] whose columns follow class index order."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    d = model.decision_function(X)
    if n_classes == 2:
        p1 = 1.0 / (1.0 + np.exp(-d))
        return np.column_stack([1 - p1, p1])
    e = np.exp(d - d.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def _make(kind: str, seed: int, **params):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    if kind == "svm":
        # decision_function scores (no Platt scaling): ranking for ROC is identical, much faster
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced", random_state=seed, **params))
    if kind == "rf":
        return RandomForestClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=seed, **params
        )
    raise ValueError(f"Unknown classical model '{kind}', choose from {MODELS}")


GRIDS = {
    "svm": [{"svc__C": c} for c in (0.3, 1.0, 3.0, 10.0)],
    "rf": [{"max_depth": d, "min_samples_leaf": leaf} for d in (None, 16) for leaf in (1, 3)],
}


def _select(kind: str, X, y, Xv, yv, seed: int, max_tune: int):
    """Pick hyper-parameters on the validation split (balanced accuracy)."""
    from sklearn.metrics import balanced_accuracy_score

    if len(Xv) == 0 or len(set(yv)) < 2:
        return {}
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))[:max_tune]
    best, best_score = {}, -1.0
    for params in GRIDS[kind]:
        m = _make(kind, seed)
        m.set_params(**params)
        m.fit(X[idx], y[idx])
        s = balanced_accuracy_score(yv, m.predict(Xv))
        print(f"    {params}: val balanced accuracy {s:.4f}")
        if s > best_score:
            best, best_score = params, s
    return best


def best_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    """Score cut-off with the highest F1 on validation cells (``y`` true = positive class).

    Training is usually balanced 50/50, but few real cells are infected (about 3% in BBBC041).
    At a cut-off of 0.5 the false alarms from the many healthy cells then outnumber the true
    ones. The validation split keeps the real mix, so it shows where the cut-off should be.
    Returns 0.5 when ``y`` doesn't hold both classes."""
    from sklearn.metrics import precision_recall_curve

    if len(y) == 0 or y.all() or not y.any():
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[int(np.argmax(f1[:-1]))])


def _plot_importance(model, out: Path, X: np.ndarray, y: np.ndarray, names: list[str], feature_names: list[str]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    imp = model.feature_importances_
    order = np.argsort(imp)[::-1]
    top = order[:15]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh([feature_names[i] for i in top][::-1], imp[top][::-1])
    ax.set_xlabel("Importance (mean decrease in impurity)")
    ax.set_title("Random Forest: most useful features")
    fig.tight_layout()
    fig.savefig(out / "feature_importance.png", dpi=150)
    plt.close(fig)

    six = order[:6]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, f in zip(axes.ravel(), six):
        ax.boxplot([X[y == k, f] for k in range(len(names))], showfliers=False)
        ax.set_xticks(range(1, len(names) + 1), names)
        ax.set_title(feature_names[f], fontsize=10)
    fig.suptitle("Top features by class (test split)")
    fig.tight_layout()
    fig.savefig(out / "feature_distributions.png", dpi=150)
    plt.close(fig)
    return [feature_names[i] for i in order]


def train_classical(
    cfg: Config,
    models: tuple[str, ...] = MODELS,
    workers: int = 8,
    max_train: int | None = None,
    max_tune: int = 4000,
    threshold: float | None = None,
    target_sensitivity: float = 0.95,
) -> list[Path]:
    """Train and evaluate classical classifiers on a prepared classification dataset.

    threshold  score above which a cell counts as positive; default: best F1 on the
               validation split (two classes only)
    """
    import joblib

    from dsip.evaluate import report_classification

    if cfg.task != "classify":
        raise ValueError("`dsip classical` works on classification configs (task: classify)")
    train_dir = cfg.output / "train"
    if not train_dir.exists():
        raise FileNotFoundError(f"{train_dir} not found. Run `dsip prepare -c <config>` first.")
    names = sorted(p.name for p in train_dir.iterdir() if p.is_dir())

    fset = str(cfg.classical.get("features", "cell"))
    _, feature_names = feature_set(fset)
    print(f"Extracting '{fset}' features (cached after the first run)")
    data = {}
    for split in ("train", "val", "test"):
        files, y = _split_files(cfg, split, names)
        X = _features(files, cfg.output / f"features_{split}.npz", workers, fset) if files else np.zeros((0, len(feature_names)))
        data[split] = (files, X, y)
        print(f"  {split}: {len(files)} images")
    files_tr, X, y = data["train"]
    copies = int(cfg.classical.get("colour_augment", 0) or 0)
    if copies and fset != "cell":
        raise ValueError("classical.colour_augment is for stained blood-cell images (features: cell)")
    if copies and len(X):
        Xj = _jitter_features(files_tr, cfg.output / f"features_train_jitter{copies}.npz", workers, copies, cfg.seed)
        X, y = np.concatenate([X, Xj]), np.concatenate([y] + [y] * copies)
        print(f"  train: + {len(Xj)} colour-jittered copies (classical.colour_augment: {copies})")
    _, Xv, yv = data["val"]
    files_te, Xt, yt = data["test"]
    if len(Xt) == 0:
        files_te, Xt, yt = data["val"]
        print("No test split: evaluating on val")
    if max_train and len(X) > max_train:
        idx = np.random.default_rng(cfg.seed).permutation(len(X))[:max_train]
        X, y = X[idx], y[idx]
        print(f"Using {max_train} random training images")

    run_dirs = []
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for kind in models:
        print(f"\n== {kind.upper()} ==")
        params = _select(kind, X, y, Xv, yv, cfg.seed, max_tune)
        model = _make(kind, cfg.seed)
        model.set_params(**params)
        t = time.time()
        model.fit(X, y)
        fit_s = time.time() - t
        print(f"  trained on {len(X)} images in {fit_s:.1f}s with {params or 'default settings'}")

        cutoff, source = threshold, "given"
        if cutoff is None:
            cutoff, source = 0.5, "default"
            if len(names) == 2 and len(Xv):
                pos = names.index(cfg.positive_class) if cfg.positive_class in names else 1
                cutoff, source = best_threshold(yv == pos, _scores(model, Xv, 2)[:, pos]), "best F1 on val"
        print(f"  score cut-off {cutoff:.3f} ({source})")

        run_dir = cfg.runs_dir / f"classical_{kind}_{stamp}"
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg.to_yaml(run_dir / RUN_CONFIG_NAME)
        joblib.dump(
            {
                "model": model,
                "kind": kind,
                "names": names,
                "feature_names": feature_names,
                "feature_set": fset,
                "params": params,
                "threshold": cutoff,
            },
            run_dir / "model.joblib",
        )
        t = time.time()
        probs = _scores(model, Xt, len(names))
        per_image_ms = 1000 * (time.time() - t) / max(1, len(Xt))
        extra = {
            "method": f"classical_{kind}",
            "n_features": len(feature_names),
            "feature_set": fset,
            "params": {k: v for k, v in params.items()},
            "n_train": len(X),
            "colour_augment": copies,
            "smear_normalise": cfg.smear_normalise,
            "threshold_source": source,
            "fit_seconds": round(fit_s, 2),
            "classify_ms_per_image_excluding_features": round(per_image_ms, 4),
        }
        report_classification(
            files_te, yt, probs, names, run_dir / "eval_test", "test", cfg.positive_class, cutoff, target_sensitivity, extra
        )
        if kind == "rf":
            ranking = _plot_importance(model, run_dir / "eval_test", Xt, yt, names, feature_names)
            (run_dir / "eval_test" / "feature_ranking.json").write_text(json.dumps(ranking, indent=2), encoding="utf-8")
        run_dirs.append(run_dir)
    print("\nCompare with the YOLO runs: dsip compare")
    return run_dirs


class ClassicalModel:
    """A trained classical classifier, applied to new cell images (e.g. cells cut out of a
    whole smear by dsip.segment)."""

    def __init__(self, run_dir: str | Path):
        import joblib

        run_dir = Path(run_dir)
        bundle = joblib.load(run_dir / "model.joblib")
        self.model = bundle["model"]
        self.names: list[str] = bundle["names"]
        self.kind: str = bundle["kind"]
        self.threshold: float = bundle.get("threshold", 0.5)  # older models have none
        self.extract, _ = feature_set(bundle.get("feature_set", "cell"))  # older models: cell
        self.cfg = load_config(run_dir / RUN_CONFIG_NAME)
        self.pipeline = self.cfg.pipeline
        # trained on crops cut from colour-normalised smears: normalise new smears the same way
        self.smear_normalise: bool = self.cfg.smear_normalise
        pos = self.cfg.positive_class
        self.pos = self.names.index(pos) if pos in self.names else len(self.names) - 1

    def cell_crops(self, smear: np.ndarray, cells: list) -> list[np.ndarray]:
        """Cut segmented cells (dsip.segment.Cell) out of a whole smear, the way the training
        crops were made: from the colour-normalised smear when the model was trained on one.
        Segmentation itself stays on the original smear."""
        if self.smear_normalise and cells:
            from dsip.stain import normalise_smear

            smear = normalise_smear(smear)
        return [c.crop(smear) for c in cells]

    def positive_scores(self, crops: list[np.ndarray], workers: int = 8) -> np.ndarray:
        """Score of the positive class (e.g. parasitized) for each cell crop."""
        from concurrent.futures import ThreadPoolExecutor

        if not crops:
            return np.zeros(0)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            X = np.stack(list(pool.map(lambda c: self.extract(self.pipeline(c)), crops)))
        return _scores(self.model, X, len(self.names))[:, self.pos]
