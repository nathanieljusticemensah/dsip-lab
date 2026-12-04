"""Tuberculosis chest X-rays: cleaning (dsip.tb), stratified splits, X-ray features (dsip.cxr),
the per-source report and the training time budget."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from dsip.config import from_dict
from dsip.cxr import FEATURE_NAMES, SIZE, extract, lung_mask

URLS = {
    "rsna": "https://www.kaggle.com/c/rsna-pneumonia-detection-challenge/data",
    "nlm": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4256233/",
    "belarus": "http://tuberculosis.by/",
}


def _cxr(seed: int, tb: bool, size: int = 256) -> np.ndarray:
    """Synthetic chest X-ray: bright body, two dark lungs, dark air at the sides. TB adds
    bright patches in the upper lungs."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size), int(rng.integers(10, 50)), np.uint8)  # air outside the body
    dx, dy = (int(v) for v in rng.integers(-size // 20, size // 20, 2))
    body = int(rng.integers(160, 210))
    cv2.ellipse(img, (size // 2 + dx, size // 2 + dy), (int(size * rng.uniform(0.42, 0.48)), int(size * 0.55)), 0, 0, 360, body, -1)
    for side in (0.3, 0.7):
        cx = int(size * side) + dx + int(rng.integers(-6, 6))
        cy = int(size * 0.47) + dy
        axes = (int(size * rng.uniform(0.1, 0.15)), int(size * rng.uniform(0.22, 0.3)))
        cv2.ellipse(img, (cx, cy), axes, float(rng.uniform(-12, 12)), 0, 360, int(rng.integers(40, 90)), -1)
        if tb:
            for _ in range(4):
                x = cx + int(rng.integers(-size * 0.07, size * 0.07))
                y = cy - axes[1] // 2 + int(rng.integers(0, size * 0.08))
                cv2.circle(img, (x, y), int(rng.integers(4, 9)), 150, -1)
    # uneven exposure, different in every image
    yy, xx = np.mgrid[:size, :size] / size
    grad = rng.uniform(-25, 25) * (xx - 0.5) + rng.uniform(-25, 25) * (yy - 0.5)
    noise = rng.normal(0, 6, img.shape)
    return np.clip(img.astype(np.float32) + grad + noise, 0, 255).astype(np.uint8)


def _fake_tb_database(root: Path, per_group: int = 12) -> None:
    from openpyxl import Workbook

    groups = {"Normal": [("rsna", per_group * 3), ("nlm", per_group)], "Tuberculosis": [("nlm", per_group), ("belarus", per_group)]}
    for folder, parts in groups.items():
        (root / folder).mkdir(parents=True)
        wb = Workbook()
        ws = wb.active
        ws.append(["FILE NAME", "FORMAT", "SIZE", "URL"])
        k = 0
        for source, n in parts:
            for _ in range(n):
                k += 1
                g = _cxr(1000 * len(folder) + k, folder == "Tuberculosis")
                img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
                if folder == "Tuberculosis" and source == "nlm":
                    img[..., 2] = np.clip(img[..., 2].astype(int) + 12, 0, 255)  # the tint shortcut
                cv2.imwrite(str(root / folder / f"{folder}-{k}.png"), img)
                ws.append([f"{folder}-{k}", "PNG", "512*512", URLS[source]])
        # an exact copy, saved as a different file: must be dropped
        if folder == "Tuberculosis":
            k += 1
            cv2.imwrite(str(root / folder / f"{folder}-{k}.png"), cv2.imread(str(root / folder / f"{folder}-1.png")))
            ws.append([f"{folder}-{k}", "PNG", "512*512", URLS["nlm"]])
        wb.save(root / f"{folder}.metadata.xlsx")


# ------------------------------------------------------------------ X-ray features


def test_lung_mask_finds_both_lungs():
    m, ok = lung_mask(_cxr(0, tb=False))
    assert ok
    n = cv2.connectedComponents(m.astype(np.uint8))[0] - 1
    assert n == 2 and 0.08 < m.mean() < 0.4
    assert not m[:, :10].any() and not m[:, -10:].any()  # not the air outside the body


def test_lung_mask_falls_back_on_a_blank_image():
    m, ok = lung_mask(np.full((SIZE, SIZE), 128, np.uint8))
    assert not ok and m.any()


def test_cxr_features_shape_and_tb_signal():
    v_n = np.stack([extract(_cxr(s, tb=False)) for s in range(6)])
    v_t = np.stack([extract(_cxr(s, tb=True)) for s in range(6)])
    assert v_n.shape == (6, len(FEATURE_NAMES)) and np.isfinite(v_n).all()
    up = FEATURE_NAMES.index("zone_upper_minus_lower")
    assert v_t[:, up].mean() > v_n[:, up].mean()  # bright upper-lobe patches
    # colour input gives the same features as grey: no tint shortcut through the features
    g = _cxr(3, tb=True)
    tinted = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    assert np.allclose(extract(g), extract(cv2.cvtColor(cv2.cvtColor(tinted, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)))


# ------------------------------------------------------------------ convert-tb


def test_convert_tb_greyscale_dedupes_and_sorts_by_source(tmp_path):
    from dsip.tb import convert

    _fake_tb_database(tmp_path / "db")
    s = convert(tmp_path / "db", tmp_path / "clean")
    assert s["kept"] == {"belarus/tuberculosis": 12, "nlm/normal": 12, "nlm/tuberculosis": 12, "rsna/normal": 36}
    assert s["dropped_duplicates"] == 1
    img = cv2.imread(str(next((tmp_path / "clean" / "nlm" / "tuberculosis").iterdir())), cv2.IMREAD_UNCHANGED)
    assert img.ndim == 2  # one channel: the tint is gone
    rows = list(csv.DictReader(open(tmp_path / "clean" / "sources.csv")))
    assert sum(r["status"] == "kept" for r in rows) == 72
    with pytest.raises(FileExistsError):
        convert(tmp_path / "db", tmp_path / "clean")
    with pytest.raises(ValueError):
        convert(tmp_path / "db", tmp_path / "db" / "clean")  # never write inside the download


def test_duplicate_groups_with_a_label_conflict_are_dropped(tmp_path):
    from dsip.tb import duplicate_groups

    a, b = _cxr(1, False), _cxr(2, True)
    groups = duplicate_groups([a, b, a.copy(), np.clip(b.astype(int) + 1, 0, 255).astype(np.uint8)])
    assert groups == [0, 1, 0, 1]


# ------------------------------------------------------------------ stratified split


def _prepare(tmp_path, name, **data):
    from dsip.prepare import prepare

    cfg = from_dict(
        {
            "name": name,
            "data": {"source": str(tmp_path / "clean"), "stratify_level": 1, "split": {"val": 0.25, "test": 0.25}, **data},
            "positive_class": "tuberculosis",
            "classical": {"features": "cxr"},
            "preprocess": [{"grayscale": {}}, {"resize": {"size": 128}}],
        }
    )
    prepare(cfg, workers=2)
    return cfg


def _nlm_split(cfg) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for r in csv.DictReader(open(cfg.output / "manifest.csv")):
        if "/nlm/" in r["source"]:
            out.setdefault(r["split"], set()).add(r["source"])
    return out


def test_stratified_split_is_per_source_and_independent_of_other_sources(tmp_path, monkeypatch):
    from dsip.tb import convert

    monkeypatch.chdir(tmp_path)
    _fake_tb_database(tmp_path / "db")
    convert(tmp_path / "db", tmp_path / "clean")
    full = _prepare(tmp_path, "tb_all")
    nlm_only = _prepare(tmp_path, "tb_nlm", exclude=["rsna/*", "belarus/*"])
    rows = list(csv.DictReader(open(full.output / "manifest.csv")))
    for source in ("rsna", "nlm", "belarus"):
        test = [r for r in rows if f"/{source}/" in r["source"] and r["split"] == "test"]
        assert test, source  # every source is represented in test
    assert _nlm_split(full) == _nlm_split(nlm_only)


def test_test_strata_hold_out_a_whole_hospital(tmp_path, monkeypatch):
    from dsip.tb import convert_nlm

    monkeypatch.chdir(tmp_path)
    _fake_nlm(tmp_path / "raw")
    convert_nlm([tmp_path / "raw" / "shenzhen", tmp_path / "raw" / "montgomery"], tmp_path / "clean", max_side=256)
    cfg = _prepare(tmp_path, "ext", test_strata=["montgomery"])
    rows = list(csv.DictReader(open(cfg.output / "manifest.csv")))
    mont = {r["split"] for r in rows if "/montgomery/" in r["source"]}
    shz = {r["split"] for r in rows if "/shenzhen/" in r["source"]}
    assert mont == {"test"} and len([r for r in rows if "/montgomery/" in r["source"]]) == 14
    assert shz == {"train", "val", "test"}  # the training hospital keeps its own split
    with pytest.raises(ValueError, match="not found"):
        _prepare(tmp_path, "typo", test_strata=["montgomeri"])
    with pytest.raises(ValueError, match="stratify_level"):
        from_dict({"name": "x", "data": {"test_strata": ["montgomery"]}})


def test_stratify_level_cannot_be_combined_with_groups():
    with pytest.raises(ValueError):
        from_dict({"name": "x", "data": {"stratify_level": 1, "group_level": 1}})
    with pytest.raises(ValueError):
        from_dict({"name": "x", "classical": {"features": "fourier"}})


def test_classical_cxr_and_source_report(tmp_path, monkeypatch):
    from dsip.classical import ClassicalModel, train_classical
    from dsip.tb import convert, source_report

    monkeypatch.chdir(tmp_path)
    _fake_tb_database(tmp_path / "db")
    convert(tmp_path / "db", tmp_path / "clean")
    cfg = _prepare(tmp_path, "tb_all")
    (rd,) = train_classical(cfg, models=("rf",), workers=2)
    m = json.loads((rd / "eval_test" / "metrics.json").read_text())
    assert m["feature_set"] == "cxr" and m["n_features"] == len(FEATURE_NAMES)
    assert ClassicalModel(rd).extract is extract

    rep = source_report(rd)
    by = rep["by_source"]
    assert set(by) == {"all", "nlm", "rsna", "belarus"}
    assert by["all"]["n"] == sum(by[s]["n"] for s in ("nlm", "rsna", "belarus"))
    assert by["rsna"]["roc_auc"] is None and by["rsna"]["n_positive"] == 0  # one class only
    assert by["nlm"]["roc_auc"] is not None
    assert (rd / "eval_test" / "source_report.json").exists()


# ------------------------------------------------------------------ time budget


def test_time_budget_stops_training_and_time_option_is_refused(monkeypatch):
    from dsip import train as train_mod

    class FakeModel:
        def add_callback(self, event, fn):
            self.event, self.fn = event, fn

    class FakeTrainer:
        stop, epoch = False, 3

    clock = iter([0.0, 30.0, 700.0])
    monkeypatch.setattr(train_mod.time, "time", lambda: next(clock))
    m = FakeModel()
    train_mod.add_time_budget(m, minutes=10)
    t = FakeTrainer()
    m.fn(t)
    assert m.event == "on_fit_epoch_end" and not t.stop  # 30 s in
    m.fn(t)
    assert t.stop  # 700 s > 10 min

    cfg = from_dict({"name": "x", "train": {"time": 0.5}})
    with pytest.raises(ValueError, match="max_minutes"):
        train_mod.train(cfg)


# ------------------------------------------------------------------ original NLM release + trace test


def _fake_nlm(root: Path, n: int = 14) -> None:
    for h, (prefix, folder) in enumerate((("CHNCXR", "shenzhen"), ("MCUCXR", "montgomery"))):
        d = root / folder / "images"
        d.mkdir(parents=True)
        for i in range(1, n + 1):
            tb = i % 2 == 0
            g = cv2.resize(_cxr(5000 + 100 * h + i, tb), (600, 500))
            if prefix == "MCUCXR":
                g = g.astype(np.uint16) * 257  # 16-bit file, like some original releases
            cv2.imwrite(str(d / f"{prefix}_{i:04d}_{int(tb)}.png"), g)
        cv2.imwrite(str(d / f"{prefix}_mask.png"), np.zeros((10, 10), np.uint8))  # not an X-ray name


def test_convert_nlm_reads_labels_and_hospitals_from_names(tmp_path):
    from dsip.tb import convert_nlm

    _fake_nlm(tmp_path / "raw")
    s = convert_nlm([tmp_path / "raw" / "shenzhen", tmp_path / "raw" / "montgomery"], tmp_path / "clean", max_side=256)
    assert s["kept"] == {"montgomery/normal": 7, "montgomery/tuberculosis": 7, "shenzhen/normal": 7, "shenzhen/tuberculosis": 7}
    img = cv2.imread(str(next((tmp_path / "clean" / "montgomery" / "normal").iterdir())), cv2.IMREAD_UNCHANGED)
    assert img.dtype == np.uint8 and img.ndim == 2 and max(img.shape) == 256
    with pytest.raises(ValueError, match="more than once"):
        convert_nlm([tmp_path / "raw" / "shenzhen", tmp_path / "raw" / "shenzhen"], tmp_path / "clean2")


def _write_clean_tree(root: Path, clip_tb_black: bool, n: int = 30, hospital: str = "hospital") -> None:
    for i in range(2 * n):
        tb = i % 2 == 1
        g = _cxr(9000 + i, tb)
        g = np.clip(g.astype(int), 3, 255).astype(np.uint8)  # no pure black anywhere ...
        if tb and clip_tb_black:
            g[g < 40] = 0  # ... except a clipping step applied to TB files only
        d = root / hospital / ("tuberculosis" if tb else "normal")
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"x{i}.png"), g)


def test_trace_test_passes_on_same_processing_and_fails_on_a_shortcut(tmp_path):
    from dsip.tb import trace_test

    _write_clean_tree(tmp_path / "same", clip_tb_black=False)
    _write_clean_tree(tmp_path / "shortcut", clip_tb_black=True)
    ok = trace_test(tmp_path / "same")
    bad = trace_test(tmp_path / "shortcut")
    assert ok["passed"] and ok["max_auc"] < 0.7, ok
    assert not bad["passed"] and bad["max_auc"] > 0.9, bad
    assert (tmp_path / "shortcut" / "trace_test.json").exists()


def test_trace_test_cli_strict_exit_code(tmp_path):
    from dsip.cli import main

    _write_clean_tree(tmp_path / "shortcut", clip_tb_black=True)
    _write_clean_tree(tmp_path / "same", clip_tb_black=False)
    assert main(["trace-test", str(tmp_path / "shortcut"), "--strict"]) == 1
    assert main(["trace-test", str(tmp_path / "same"), "--strict"]) == 0


def test_trace_test_require_judges_only_the_named_sources(tmp_path):
    from dsip.cli import main
    from dsip.tb import trace_test

    _write_clean_tree(tmp_path / "mixed", clip_tb_black=True, hospital="train_site")
    _write_clean_tree(tmp_path / "mixed", clip_tb_black=False, hospital="test_site")
    assert not trace_test(tmp_path / "mixed")["passed"]  # any source failing fails the whole test
    r = trace_test(tmp_path / "mixed", require=["test_site"])
    assert r["passed"] and r["required"] == ["test_site"] and r["by_source"]["train_site"]["auc"] > 0.9
    assert main(["trace-test", str(tmp_path / "mixed"), "--strict", "--require", "test_site"]) == 0
    assert main(["trace-test", str(tmp_path / "mixed"), "--strict", "--require", "train_site"]) == 1
    with pytest.raises(ValueError, match="not tested"):
        trace_test(tmp_path / "mixed", require=["elsewhere"])


def test_lung_crop_cuts_to_the_chest():
    from dsip.preprocess import Pipeline

    g = np.zeros((400, 440), np.uint8)
    g[40:360, 60:380] = _cxr(7, tb=False, size=320)  # chest inside a black frame
    out = Pipeline([{"lung_crop": {"margin": 0.1}}])(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
    assert out.shape[0] < 300 and out.shape[1] < 300  # lungs found: not the fallback box
    assert (out.max(axis=2) == 0).mean() < 0.05  # the black frame is gone
    blank = Pipeline([{"lung_crop": {}}])(np.full((300, 300, 3), 128, np.uint8))
    assert blank.shape[:2] == (246, 260)  # no lungs: the fixed central box (0.12-0.80 x 0.14-0.86) + 10% margin


def test_lung_crop_mirrors_a_one_sided_mask(monkeypatch):
    """Only the right lung found (e.g. an opacity hides the left): the crop is still centred."""
    import dsip.cxr
    from dsip.preprocess import Pipeline

    m = np.zeros((256, 256), bool)
    m[64:192, 160:224] = True  # columns 160-223 only
    monkeypatch.setattr(dsip.cxr, "lung_mask", lambda gray: (m, True))
    img = np.tile(np.arange(256, dtype=np.uint8), (256, 1))  # pixel value = column index
    out = Pipeline([{"lung_crop": {"margin": 0.0}}])(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))[..., 0]
    assert out[0, 0] == 32 and out[0, -1] == 223  # columns 32-223: mirrored to both sides


def test_trace_test_reads_prepared_data_through_the_manifest(tmp_path, monkeypatch):
    from dsip.prepare import prepare
    from dsip.tb import trace_test

    monkeypatch.chdir(tmp_path)
    _write_clean_tree(tmp_path / "shortcut", clip_tb_black=True)
    cfg = from_dict({"name": "p", "data": {"source": str(tmp_path / "shortcut"), "stratify_level": 1}, "preprocess": [{"grayscale": {}}]})
    prepare(cfg, workers=2)
    r = trace_test(cfg.output)
    assert set(r["by_source"]) == {"hospital"} and not r["passed"]
    assert (cfg.output / "trace_test.json").exists()
