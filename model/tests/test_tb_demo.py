"""Tests for the chest X-ray web demo (synthetic X-rays, a stand-in for the YOLO classifier)."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from test_tb import _cxr

from dsip.config import from_dict
from dsip.tb_demo import analyse, as_cxr, build, heat_note, load_samples, quality_html, result_html

PREPROCESS = [{"grayscale": {}}, {"lung_crop": {"margin": 0.1}}, {"hist_eq": {}}, {"resize": {"size": 128}}]


class FakePredictor:
    """TB score = brightness of the top-left quarter of the model input (so hiding it drops the score)."""

    def __init__(self):
        self.cfg = from_dict({"name": "t", "positive_class": "tuberculosis", "preprocess": PREPROCESS, "train": {"imgsz": 128}})
        self.pipeline = self.cfg.pipeline
        self.names = ["normal", "tuberculosis"]
        self.pos = 1
        self.threshold = 0.5
        self.model = SimpleNamespace(predict=lambda batch, imgsz, verbose: [self._result(b) for b in batch])

    @staticmethod
    def _p(x):
        h, w = x.shape[:2]
        return float(x[: h // 2, : w // 2].mean() / 255)

    def _result(self, x):
        p = self._p(x)
        return SimpleNamespace(probs=SimpleNamespace(data=np.array([1 - p, p])))

    def classify(self, x):
        p = self._p(x)
        return ("tuberculosis" if p >= 0.5 else "normal"), {"normal": 1 - p, "tuberculosis": p}


class FakeClassical:
    threshold = 0.4

    def positive_scores(self, images):
        return np.array([0.3] * len(images))


def _framed_cxr() -> np.ndarray:
    g = np.zeros((400, 440), np.uint8)
    g[40:360, 60:380] = _cxr(7, tb=True, size=320)
    return g


def test_analyse_runs_the_runs_own_pipeline_and_explains_the_score():
    pred = FakePredictor()
    a = analyse(_framed_cxr(), pred, FakeClassical(), truth="tuberculosis", source="montgomery")
    assert a.lungs_found and len(a.steps) == 1 + len(PREPROCESS)
    assert a.model_input.shape[:2] == (128, 128)
    assert a.score == pytest.approx(FakePredictor._p(pred.pipeline(cv2.cvtColor(_framed_cxr(), cv2.COLOR_GRAY2BGR))))
    assert a.classical == 0.3 and a.heat.shape == (128, 128, 3)
    assert a.extra["max_drop"] > 0  # hiding part of the top-left quarter lowers the score
    assert "lowers the TB score" in heat_note(a) or "largest drop" in heat_note(a)
    assert analyse(_framed_cxr(), pred, explain=False).heat is None


def test_result_shows_the_call_the_known_answer_and_warnings():
    pred = FakePredictor()
    a = analyse(_framed_cxr(), pred, FakeClassical(), truth="tuberculosis", source="montgomery")
    low, high = result_html(a, 0.01, "Random Forest", 0.4, note="<b>Trial</b>"), result_html(a, 0.99)
    assert "Signs of tuberculosis" in low and "is right" in low and "never trained on" in low
    assert "<td>0.30</td><td>normal</td>" in low  # classical score below its own cut-off (0.4)
    assert "No sign of tuberculosis" in high and "is wrong" in high
    assert "&lt;b&gt;Trial" in low  # text is escaped
    blank = analyse(np.full((300, 300), 128, np.uint8), pred)
    assert not blank.lungs_found and "lungs were not found" in result_html(blank, 0.5)


def test_quality_panel_puts_the_external_hospital_first():
    report = {
        "threshold": 0.5,
        "by_source": {
            "all": {"n": 238, "n_positive": 109, "sensitivity": 0.61, "specificity": 0.87, "roc_auc": 0.83},
            "montgomery": {"n": 138, "n_positive": 58, "sensitivity": 0.43, "specificity": 0.925, "roc_auc": 0.754},
            "shenzhen": {"n": 100, "n_positive": 51, "sensitivity": 0.82, "specificity": 0.78, "roc_auc": 0.895},
        },
    }
    page = quality_html(report)
    assert page.index("never trained on") < page.index("same hospital")
    assert "0.75" in page and "43%" in page and "92%" in page  # 0.925 -> 92% (round half to even)
    assert "No test report" in quality_html(None)


def test_as_cxr_handles_colour_16_bit_and_large_uploads():
    rgb = np.zeros((2000, 1000, 3), np.uint8)
    assert as_cxr(rgb).shape == (1024, 512) and as_cxr(rgb).dtype == np.uint8
    deep = (np.arange(100 * 100, dtype=np.uint16).reshape(100, 100) * 6)
    g = as_cxr(deep)
    assert g.dtype == np.uint8 and g.max() >= 254 and g.min() == 0  # stretched like load_gray8 (truncates)


def test_samples_read_answers_from_folders_tb_first(tmp_path):
    for rel in ("montgomery/normal/a.png", "montgomery/tuberculosis/b.png", "loose.png"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(tmp_path / rel), _cxr(1, tb=False, size=64))
    s = load_samples(tmp_path)
    assert [(p.name, lab, src) for p, lab, src in s] == [
        ("b.png", "tuberculosis", "montgomery"),
        ("loose.png", None, None),
        ("a.png", "normal", "montgomery"),
    ]
    assert load_samples(None) == []
    with pytest.raises(FileNotFoundError):
        load_samples(tmp_path / "missing")


def test_page_builds(tmp_path):
    pytest.importorskip("gradio")
    (tmp_path / "montgomery" / "normal").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "montgomery" / "normal" / "a.png"), _framed_cxr())
    page = build(FakePredictor(), FakeClassical(), load_samples(tmp_path), report=None, classical_name="Random Forest")
    assert page.fns  # event handlers are wired


def test_lab_demo_puts_both_projects_on_one_page(tmp_path):
    pytest.importorskip("gradio")
    from dsip import lab_demo
    from test_smear_demo import FakeClassifier

    (tmp_path / "montgomery" / "normal").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "montgomery" / "normal" / "a.png"), _framed_cxr())
    tb = {"pred": FakePredictor(), "samples": load_samples(tmp_path)}
    page = lab_demo.build({"clf": FakeClassifier(), "method": "SVM"}, tb)
    cfg = page.get_config_file()
    tabs = [c["props"].get("label") for c in cfg["components"] if c["type"] == "tabitem"]
    assert tabs == ["Malaria: blood smears", "Tuberculosis: chest X-rays"]
    loads = [d for d in cfg["dependencies"] if any(tr[1] == "load" for tr in d["targets"])]
    # the load events (each tab opens its first example, plus the light-mode script) are on the
    # page itself, not on a nested page a browser might never load
    assert len(loads) == 3 and {tr[0] for d in loads for tr in d["targets"]} == {page._id}
    only_tb = lab_demo.build(None, tb).get_config_file()
    assert [c["props"].get("label") for c in only_tb["components"] if c["type"] == "tabitem"] == ["Tuberculosis: chest X-rays"]
    with pytest.raises(ValueError, match="Nothing to show"):
        lab_demo.build(None, None)
