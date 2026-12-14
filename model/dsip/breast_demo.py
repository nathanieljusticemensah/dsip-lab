"""Breast cancer section of the lab demo: H&E microscopy images, benign vs malignant.

Without a trained run it shows the plan (dataset, method, how to train), marked as in progress.
Given a run (``dsip lab-demo --breast-run runs/breast_breakhis/<time>``) it classifies uploaded
images with that run's own preprocessing and shows its test results.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import cv2
import numpy as np

DEFAULT_CONFIG = "configs/breast_histopathology_breakhis.yaml"

CSS = """
.br-page { --ink: #2b1630; --rose: #9b2c5e; --paper: #f7e9f0; --teal: #2f7f79; color: var(--ink); }
.br-title { font-size: 2.1rem; line-height: 1.15; font-weight: 700; margin: .4rem 0 .3rem; color: var(--rose); }
.br-lead { font-size: 1.05rem; color: var(--ink); max-width: 75ch; margin: .3rem 0 0; }
.br-card { background: var(--paper); border-left: 8px solid var(--rose); padding: 1.1rem 1.3rem; color: var(--ink); }
.br-card p, .br-card li { font-size: 1.05rem; color: var(--ink); margin: 0 0 .5rem; }
.br-card .answer { font-size: 1.9rem; line-height: 1.15; font-weight: 700; margin-bottom: .6rem; }
.br-card .status { display: inline-block; background: #fff4d6; padding: .2rem .6rem; font-weight: 700; margin-bottom: .8rem; }
.br-card table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
.br-card th, .br-card td { padding: .35rem .3rem !important; border: 0 !important; border-bottom: 1px solid #d9b3c6 !important;
  text-align: right !important; background: none !important; color: var(--ink) !important; font-weight: 400; }
.br-card th:first-child { text-align: left !important; }
.br-card code { background: #fff; padding: 0 .25rem; }
.br-card .right { font-weight: 700; color: var(--teal); } .br-card .wrong { font-weight: 700; color: #c81046; }
.br-section { font-size: 1.35rem; font-weight: 700; color: var(--rose); margin: 1.2rem 0 .1rem; }
"""


def plan_html(cfg) -> str:
    """What the breast project will do, from its config (shown until a model is trained)."""
    data = cfg.raw.get("data", {})
    steps = ", ".join(next(iter(s)) if isinstance(s, dict) else str(s) for s in cfg.preprocess) or "none"
    group = "patient-grouped (all images of one patient in one split)" if data.get("group_pattern") else "per image"
    return (
        '<div class="br-card"><span class="status">Model in progress</span>'
        "<p><strong>Task:</strong> classify H&amp;E-stained breast tumour microscopy images as benign or malignant.</p>"
        "<p><strong>Data:</strong> BreakHis (Spanhol et al., 2016): 7,909 images from 82 patients at 40x-400x "
        "magnification, 2,480 benign and 5,429 malignant.</p>"
        f"<p><strong>Split:</strong> {html.escape(group)}, so the test patients are never seen in training.</p>"
        f"<p><strong>Preprocessing:</strong> {html.escape(steps)}.</p>"
        f"<p><strong>Model:</strong> {html.escape(cfg.model)}, judged by balanced accuracy, sensitivity and specificity "
        "(the classes are unbalanced: 31% benign).</p>"
        f"<p><strong>Config:</strong> <code>{html.escape(str(getattr(cfg, '_path', DEFAULT_CONFIG)))}</code>. "
        "Once trained, start the demo with <code>--breast-run runs/breast_breakhis/&lt;time&gt;</code> and this "
        "tab classifies uploaded images.</p></div>"
    )


def metrics_html(run_dir: Path) -> str:
    p = Path(run_dir) / "eval_test" / "metrics.json"
    if not p.exists():
        return '<p class="br-lead">No test results for this run yet (run <code>dsip evaluate</code> on it).</p>'
    m = json.loads(p.read_text(encoding="utf-8"))
    t = m.get("at_threshold", {})
    rows = [
        ("Test images", f"{m.get('n_images', '-')}"),
        ("Balanced accuracy", f"{m['balanced_accuracy']:.2f}" if "balanced_accuracy" in m else "-"),
        ("AUC", f"{m['roc_auc']:.2f}" if m.get("roc_auc") is not None else "-"),
        ("Malignant found (sensitivity)", f"{t['sensitivity']:.0%}" if "sensitivity" in t else "-"),
        ("Benign cleared (specificity)", f"{t['specificity']:.0%}" if "specificity" in t else "-"),
    ]
    body = "".join(f'<tr><th scope="row">{a}</th><td>{b}</td></tr>' for a, b in rows)
    return f'<div class="br-card"><table><tbody>{body}</tbody></table></div>'


def result_html(scores: dict[str, float], positive: str, threshold: float, truth: str | None = None) -> str:
    p = float(scores.get(positive, 0.0))
    called = positive if p >= threshold else next((k for k in scores if k != positive), "benign")
    answer = "Looks malignant" if p >= threshold else "Looks benign"
    body = "".join(f'<tr><th scope="row">{html.escape(k)}</th><td>{v:.2f}</td></tr>' for k, v in sorted(scores.items()))
    verdict = ""
    if truth:
        right = truth == called
        body += f'<tr><th scope="row"><strong>Known answer</strong></th><td><strong>{html.escape(truth)}</strong></td></tr>'
        verdict = f'<p class="{"right" if right else "wrong"}">The model is {"right" if right else "wrong"} on this image.</p>'
    return (
        f'<div class="br-card"><p class="answer">{answer}</p>'
        f"<p>Malignant score <strong>{p:.2f}</strong> (called malignant from {threshold:.2f})</p>{verdict}"
        f"<table><tbody>{body}</tbody></table></div>"
    )


# Ruifrok & Johnston (2001) H&E stain vectors (rows: haematoxylin, eosin, residual), in RGB optical density
_HED = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
_HED = _HED / np.linalg.norm(_HED, axis=1, keepdims=True)


H_FULL = 1.2  # haematoxylin optical density shown at full strength (~99th percentile of BreakHis)


def haematoxylin(rgb: np.ndarray) -> np.ndarray:
    """Colour deconvolution: how much haematoxylin (the purple stain of cell nuclei) each pixel
    holds, as 8-bit grey (white = H_FULL or more). Beer-Lambert: optical density = -log(light
    passed). A fixed scale, not per image, so images can be compared: tissue with few nuclei
    stays pale."""
    od = -np.log((rgb.astype(np.float64) + 1) / 256)
    h = (od.reshape(-1, 3) @ np.linalg.inv(_HED))[:, 0].reshape(rgb.shape[:2])
    return (np.clip(h / H_FULL, 0, 1) * 255).astype(np.uint8)


def _lightness(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0]


def process(pred, bgr: np.ndarray, explain: bool = True) -> dict:
    """Run one H&E image through the run's own preprocessing and the classifier.

    Returns the scores, the steps to show [(RGB, caption)], and (with ``explain``) the occlusion
    map. The first steps are what the model really gets; the last ones only illustrate."""
    steps = [(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), "1. Original: H&E stain, nuclei purple, tissue pink")]
    x, before_clahe = bgr, None
    for k, (name, out) in enumerate(pred.pipeline.trace(bgr), 2):
        if name.startswith("clahe"):
            before_clahe = x
        x = out
        steps.append((cv2.cvtColor(out, cv2.COLOR_BGR2RGB), f"{k}. {name}" + ("  (model input)" if k == len(pred.pipeline.steps) + 1 else "")))
    _, scores = pred.classify(x)
    if before_clahe is not None:  # make the contrast step visible: it works on lightness only
        steps.append((cv2.cvtColor(_lightness(before_clahe), cv2.COLOR_GRAY2RGB), "Illustration: lightness before CLAHE"))
        steps.append((cv2.cvtColor(_lightness(x), cv2.COLOR_GRAY2RGB), "Illustration: lightness after CLAHE (local contrast boost)"))
    stained = before_clahe if before_clahe is not None else x  # real stain amounts, not contrast-boosted
    h = haematoxylin(cv2.cvtColor(stained, cv2.COLOR_BGR2RGB)).astype(np.float32)[..., None] / 255
    purple = (255 - h * (255 - np.array([75, 30, 120], np.float32))).astype(np.uint8)  # stain on white
    steps.append((purple, "Illustration: haematoxylin only (colour deconvolution): the nuclei"))
    out = {"scores": scores, "steps": steps, "heat": None, "max_drop": None}
    if explain:
        from dsip.tb_demo import occlusion_map

        drop, out["heat"] = occlusion_map(pred, x)
        out["max_drop"] = float(drop.max())
    return out


def heat_note(max_drop: float | None, score: float | None = None) -> str:
    """One line on how to read the occlusion map, given the largest score drop and the score."""
    if max_drop is None:
        return ""
    if max_drop >= 0.1:
        text = f"Hiding the brightest part lowers the malignant score by {max_drop:.2f}: the score leans on that area."
    elif score is not None and (score >= 0.9 or score <= 0.1):
        text = (f"The model is so sure (score {score:.2f}) that hiding any one small part changes nothing "
                f"(largest drop {max_drop:.2f}): it reads the whole tissue pattern, not one spot.")  # fmt: skip
    else:
        text = f"No single part changes the score much (largest drop {max_drop:.2f}): the evidence is spread over the tissue."
    return f'<p class="br-lead">{text}</p>'


START = '<div class="br-card"><p>Choose an example or upload a tissue image to start.</p></div>'


def contents(page, cfg, pred=None, run_dir: Path | None = None, samples=None) -> None:
    """Add the breast section to ``page``. ``pred``: a dsip.predict.Predictor, or None for the plan."""
    import gradio as gr

    with gr.Column(elem_classes="br-page"):
        gr.HTML(
            '<h1 class="br-title">Breast cancer in tissue microscopy</h1>'
            '<p class="br-lead">Is a stained breast tissue image benign or malignant? '
            "Student project: not for diagnosing patients.</p>"
        )
        if pred is None:
            gr.HTML(plan_html(cfg))
            return
        positive = cfg.positive_class or pred.names[-1]
        samples = samples or []
        cache: dict[int, tuple] = {}
        with gr.Row():
            with gr.Column(scale=3, min_width=420):
                shown = gr.Image(label="Tissue image", interactive=False, height=380)
                upload = gr.Image(label="Upload a tissue image (H&E)", type="numpy", sources=["upload"], height=150)
            with gr.Column(scale=2, min_width=340):
                answer = gr.HTML(START)
                threshold = gr.Slider(0.01, 0.99, value=0.5, step=0.01, label="Score needed to call it malignant",
                                      info="Lower catches more cancers but raises more false alarms")  # fmt: skip
                if samples:
                    examples = gr.Gallery(
                        [str(p) for p, _ in samples], label="Example images (test patients)", columns=3,
                        height=300, allow_preview=False, object_fit="cover", interactive=False,
                    )  # fmt: skip
        gr.HTML('<h2 class="br-section">Where the score comes from</h2>'
                '<p class="br-lead">Brighter = the malignant score drops more when that part of the image is hidden.</p>')  # fmt: skip
        heat = gr.Image(show_label=False, interactive=False, height=380)
        heat_text = gr.HTML()
        gr.HTML('<h2 class="br-section">How the program gets there</h2>'
                '<p class="br-lead">The numbered steps are what the model gets. The illustrations show what the contrast '
                "step changes and where the nuclei are.</p>")  # fmt: skip
        steps = gr.Gallery(show_label=False, columns=3, height=620, object_fit="contain", interactive=False)
        gr.HTML('<h2 class="br-section">How good is this model?</h2>')
        gr.HTML(metrics_html(run_dir) if run_dir else "")
        state = gr.State(None)

        def analyse(rgb: np.ndarray, truth: str | None = None):
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if rgb.ndim == 3 else cv2.cvtColor(rgb, cv2.COLOR_GRAY2BGR)
            r = process(pred, bgr.astype(np.uint8))
            return {"scores": r["scores"], "truth": truth}, rgb, r

        def view(a, rgb, r, t):
            if a is None:
                return None, None, START, None, "", []
            return a, rgb, result_html(a["scores"], positive, t, a["truth"]), r["heat"], heat_note(r["max_drop"], float(a["scores"].get(positive, 0.0))), r["steps"]

        def on_upload(image, t):
            return view(*analyse(image), t) if image is not None else view(None, None, None, t)

        def sample(i: int):
            if i not in cache:
                from dsip.preprocess import load_image

                path, truth = samples[i]
                cache[i] = analyse(cv2.cvtColor(load_image(path), cv2.COLOR_BGR2RGB), truth)
            return cache[i]

        def on_sample(t, evt: gr.SelectData):
            return view(*sample(evt.index), t)

        on_sample.__annotations__["evt"] = gr.SelectData  # see smear_demo: Gradio can't resolve string hints

        def on_load(t):
            return view(*sample(0), t) if samples else view(None, None, None, t)

        def rethreshold(a, t):
            return result_html(a["scores"], positive, t, a["truth"]) if a else START

        outputs = [state, shown, answer, heat, heat_text, steps]
        upload.upload(on_upload, [upload, threshold], outputs)
        if samples:
            examples.select(on_sample, threshold, outputs)
        threshold.release(rethreshold, [state, threshold], answer)
        page.load(on_load, threshold, outputs)


def load_samples(folder: str | Path | None) -> list[tuple[Path, str | None]]:
    """(path, known label) of every example image; the label is the folder name (benign / malignant)."""
    if not folder:
        return []
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Samples folder not found: {folder}")
    from dsip.preprocess import IMAGE_EXTENSIONS

    found = [(f, f.parent.name if f.parent.name in ("benign", "malignant") else None)
             for f in sorted(folder.rglob("*")) if f.suffix.lower() in IMAGE_EXTENSIONS]  # fmt: skip
    return sorted(found, key=lambda s: (s[1] != "malignant", str(s[0])))


def load_models(config: str | Path | None = None, run: str | Path | None = None):
    """(config, predictor or None, run folder or None). With ``run``, its own saved config is used."""
    from dsip.config import load_config, resolve_run

    if run:
        run_dir, cfg = resolve_run(str(run), str(config) if config else None)
        from dsip.predict import Predictor

        return cfg, Predictor(cfg, run_dir), run_dir
    path = Path(config or DEFAULT_CONFIG)
    cfg = load_config(path)
    cfg._path = path
    return cfg, None, None
