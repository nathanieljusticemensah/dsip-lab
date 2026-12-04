"""Web demo for chest X-rays (tuberculosis): the TB score of the YOLO classifier (and of the
classical model, if given), every preprocessing step the model sees, where in the image the
score comes from, and how well the model did on a hospital it never trained on.

    pip install -e ".[demo]"
    dsip tb-demo --run runs/tb_nlm/yolo [--classical runs/tb_nlm/classical_rf_<time>] \\
        --samples data/demo_cxr

``--samples`` is a folder of example X-rays. Laid out as ``<hospital>/<label>/*.png`` (the
``convert-nlm`` layout), the known answer is shown next to the scores. The model-quality panel
reads ``eval_test/source_report.json`` of the run (written by ``dsip tb-report``).
"""

from __future__ import annotations

import html
import inspect
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from dsip.preprocess import IMAGE_EXTENSIONS

MAX_SIDE = 1024  # as `dsip convert-nlm` stored the training X-rays
OCCLUDE_GRID = 8  # the model input is covered by an 8 x 8 grid of patches, one at a time
HEAT_FULL = 0.15  # TB-score drop shown in full colour on the occlusion map
SOURCE_NAMES = {
    "montgomery": "Montgomery County, USA",
    "shenzhen": "Shenzhen, China",
}
TB_RGB = (200, 16, 70)
NORMAL_RGB = (47, 127, 121)


@dataclass
class CxrAnalysis:
    gray: np.ndarray  # the X-ray as the model's data pipeline receives it (8-bit grey)
    lungs: np.ndarray  # RGB: the X-ray with the lung outline and the crop box
    lungs_found: bool
    steps: list[tuple[np.ndarray, str]]  # (RGB, caption), in order
    model_input: np.ndarray  # BGR, what the YOLO classifier sees
    score: float  # YOLO TB score, 0-1
    heat: np.ndarray | None = None  # RGB: occlusion map over the model input
    classical: float | None = None  # classical model TB score
    truth: str | None = None  # known label, when the example's folder says so
    source: str | None = None  # hospital of the example
    extra: dict = field(default_factory=dict)


def as_cxr(img: np.ndarray) -> np.ndarray:
    """Any upload (RGB / grey / 16-bit) -> 8-bit grey, longest side at most MAX_SIDE."""
    g = img
    if g.ndim == 3:
        g = cv2.cvtColor(g[..., :3], cv2.COLOR_RGB2GRAY)
    if g.dtype != np.uint8:
        g = cv2.normalize(g.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if max(g.shape) > MAX_SIDE:
        f = MAX_SIDE / max(g.shape)
        g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return g


def _rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _small(img: np.ndarray, side: int = 512) -> np.ndarray:
    f = min(1.0, side / max(img.shape[:2]))
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else img


def lung_view(gray: np.ndarray, margin: float = 0.1) -> tuple[np.ndarray, bool]:
    """RGB X-ray with the lung outline (green; red dashed ellipse when not found) and the box
    that lung_crop keeps (yellow)."""
    from dsip.cxr import SIZE, lung_mask
    from dsip.preprocess import lung_box

    h, w = gray.shape
    mask, found = lung_mask(cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
    out = _rgb(gray)
    unit = max(1, round(max(h, w) / 400))
    big = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (60, 200, 90) if found else (220, 50, 50), 2 * unit)
    (y0, y1, x0, x1), _ = lung_box(gray, margin)  # the same rule lung_crop uses
    cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), (240, 200, 30), 2 * unit)
    return out, found


def occlusion_map(pred, x: np.ndarray, grid: int = OCCLUDE_GRID) -> tuple[np.ndarray, np.ndarray]:
    """How much the TB score drops when each patch of the model input is greyed out.

    Model-agnostic (no gradients): the input is covered one patch at a time with mid-grey and
    re-scored, all in one batch. Returns (drop per patch [grid x grid], RGB overlay)."""
    h, w = x.shape[:2]
    ys = np.linspace(0, h, grid + 1).astype(int)
    xs = np.linspace(0, w, grid + 1).astype(int)
    batch = []
    for i in range(grid):
        for j in range(grid):
            b = x.copy()
            b[ys[i] : ys[i + 1], xs[j] : xs[j + 1]] = 128
            batch.append(b)
    results = pred.model.predict(batch, imgsz=pred.cfg.imgsz, verbose=False)
    base = _tb_score(pred, x)
    pos = pred.pos if pred.pos is not None else len(pred.names) - 1
    drop = np.array([base - float(r.probs.data[pos]) for r in results]).reshape(grid, grid)
    heat = cv2.resize(np.clip(drop, 0, None), (w, h), interpolation=cv2.INTER_LINEAR)
    # absolute scale: full colour at a drop of HEAT_FULL or more, so an X-ray whose score
    # no patch changes shows (almost) nothing instead of magnified noise
    norm = (np.clip(heat / HEAT_FULL, 0, 1) * 255).astype(np.uint8)
    colour = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    alpha = (norm.astype(np.float32) / 255 * 0.6)[..., None]
    blend = (x.astype(np.float32) * (1 - alpha) + colour.astype(np.float32) * alpha).astype(np.uint8)
    return drop, cv2.cvtColor(blend, cv2.COLOR_BGR2RGB)


def _tb_score(pred, x: np.ndarray) -> float:
    _, scores = pred.classify(x)
    pos = pred.cfg.positive_class
    return float(scores.get(pos, list(scores.values())[-1]))


def analyse(gray: np.ndarray, pred, clf=None, truth: str | None = None, source: str | None = None, explain: bool = True) -> CxrAnalysis:
    """Run the YOLO classifier (and the classical model) on one grey X-ray."""
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    margin = next((p.get("margin", 0.1) for n, p in pred.pipeline.steps if n == "lung_crop"), 0.1)
    lungs, found = lung_view(gray, margin)
    steps = [(_small(lungs), "1. X-ray: lungs found (green) and the part kept (yellow)" if found
              else "1. X-ray: lungs NOT found (red), a fixed central box is kept (yellow)")]  # fmt: skip
    x = bgr
    for k, (name, out) in enumerate(pred.pipeline.trace(bgr), 2):
        x = out
        steps.append((_small(_rgb(out)), f"{k}. {name}"))
    score = _tb_score(pred, x)
    heat, extra = None, {}
    if explain:
        drop, heat = occlusion_map(pred, x)
        extra["max_drop"] = float(drop.max())
    classical = float(clf.positive_scores([bgr])[0]) if clf is not None else None
    return CxrAnalysis(gray, lungs, found, steps, x, score, heat, classical, truth, source, extra)


def heat_note(a: CxrAnalysis | None) -> str:
    """One line that says how to read the occlusion map of ``a``."""
    if a is None or "max_drop" not in a.extra:
        return ""
    d = a.extra["max_drop"]
    if d >= 0.1:
        text = f"Hiding the brightest part lowers the TB score by {d:.2f}: the score leans on that area."
    else:
        text = (f"No single part changes the score much (largest drop {d:.2f}): the model's evidence is "
                "spread over the image, or the score is low anyway.")  # fmt: skip
    return f'<p class="tb-lead">{text}</p>'


def _call(score: float, t: float) -> str:
    return "TB" if score >= t else "normal"


def result_html(a: CxrAnalysis, t: float, classical_name: str = "", classical_t: float = 0.5, note: str = "") -> str:
    tb = a.score >= t
    answer = "Signs of tuberculosis" if tb else "No sign of tuberculosis"
    rows = [("YOLO classifier", a.score, _call(a.score, t))]
    if a.classical is not None:
        rows.append((f"Classical, {classical_name}" if classical_name else "Classical", a.classical, _call(a.classical, classical_t)))
    body = "".join(
        f'<tr><th scope="row">{html.escape(n)}</th><td>{s:.2f}</td><td>{c}</td></tr>' for n, s, c in rows
    )  # fmt: skip
    if a.truth:
        right = (a.truth == "tuberculosis") == tb
        body += (
            f'<tr class="truth"><th scope="row">Known answer</th><td></td><td>{"TB" if a.truth == "tuberculosis" else "normal"}</td></tr>'
        )
        verdict = f'<p class="{"right" if right else "wrong"}">The YOLO classifier is {"right" if right else "wrong"} on this X-ray.</p>'
    else:
        verdict = ""
    where = ""
    if a.source:
        trained = "never trained on" if a.source == "montgomery" else "same hospital as the training X-rays"
        where = f"<p>Example from {html.escape(SOURCE_NAMES.get(a.source, a.source))} ({trained}).</p>"
    warn = (
        ""
        if a.lungs_found
        else '<p class="warn">The lungs were not found, so a fixed central box was used: treat this score with extra care. '
        "Is this a frontal chest X-ray?</p>"
    )
    return (
        f'<div class="tb-result {"tb" if tb else "ok"}"><p class="answer">{answer}</p>'
        f"<p>TB score <strong>{a.score:.2f}</strong> (called TB from {t:.2f})</p>{verdict}{where}{warn}"
        '<table><thead><tr><th scope="col">Model</th><th scope="col">TB score</th><th scope="col">Call</th></tr></thead>'
        f"<tbody>{body}</tbody></table>"
        + (f'<p class="note">{html.escape(note)}</p>' if note else "")
        + "</div>"
    )


def quality_html(report: dict | None) -> str:
    """How the model did on held-out X-rays, per hospital (from source_report.json)."""
    if not report:
        return '<p class="tb-lead">No test report for this run (run `dsip tb-report` on it).</p>'
    by = report.get("by_source", {})
    t = report.get("threshold", 0.5)
    rows = []
    for key, label in (("montgomery", "Montgomery, USA: never trained on"), ("shenzhen", "Shenzhen, China: same hospital as training")):
        if key in by:
            e = by[key]
            auc = f"{e['roc_auc']:.2f}" if e.get("roc_auc") is not None else "-"
            rows.append(
                f'<tr><th scope="row">{label}</th><td>{e["n"]}</td><td>{e.get("n_positive", "-")}</td><td>{auc}</td>'
                f'<td>{e["sensitivity"]:.0%}</td><td>{e["specificity"]:.0%}</td></tr>'
            )  # fmt: skip
    if not rows:
        return '<p class="tb-lead">The test report has no per-hospital rows.</p>'
    return (
        '<div class="tb-quality"><table><thead><tr><th scope="col">Test X-rays from</th><th scope="col">X-rays</th>'
        '<th scope="col">With TB</th><th scope="col">AUC</th><th scope="col">TB found</th><th scope="col">Normal cleared</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table>'
        f'<p class="tb-lead">At a cut-off of {t:.2f}. AUC: 0.5 = guessing, 1.0 = perfect. The Montgomery row is the honest '
        "one: the Shenzhen X-rays still carry traces of how their files were made, which can inflate that row. "
        "On the Kaggle TB database, where such traces are strong, the same kind of model scores 0.99 and means little.</p></div>"
    )


def load_samples(folder: str | Path | None) -> list[tuple[Path, str | None, str | None]]:
    """(path, known label, hospital) of every example X-ray; TB examples first."""
    if not folder:
        return []
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Samples folder not found: {folder}")
    out = []
    for f in sorted(folder.rglob("*")):
        if f.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        rel = f.relative_to(folder).parts
        label = rel[-2] if len(rel) >= 2 and rel[-2] in ("normal", "tuberculosis") else None
        source = rel[-3] if label and len(rel) >= 3 else None
        out.append((f, label, source))
    return sorted(out, key=lambda s: (s[1] != "tuberculosis", str(s[0])))


def load_report(run_dir: Path) -> dict | None:
    p = Path(run_dir) / "eval_test" / "source_report.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&display=swap');
.gradio-container, .gradio-container button, .gradio-container input {
  font-family: 'Atkinson Hyperlegible', Verdana, sans-serif !important; }
.gradio-container { background: #eef1f5 !important; max-width: 1480px !important; }
.tb-page { --ink: #14202e; --film: #1f3a5a; --paper: #e6edf5; --crimson: #c81046; --teal: #2f7f79;
  --block-info-text-color: var(--ink); --body-text-color-subdued: var(--ink); color: var(--ink); }
.tb-title { font-size: 2.1rem; line-height: 1.15; font-weight: 700; margin: .4rem 0 .3rem; color: var(--film); }
.tb-lead { font-size: 1.05rem; color: var(--ink); max-width: 75ch; margin: .3rem 0 0; }
.tb-result { background: var(--paper); border-left: 8px solid var(--teal); padding: 1.1rem 1.3rem; color: var(--ink); }
.tb-result.tb { border-left-color: var(--crimson); }
.tb-result p { margin: 0 0 .7rem; font-size: 1.1rem; color: var(--ink); }
.tb-result .answer { font-size: 1.9rem; line-height: 1.15; font-weight: 700; }
.tb-result .right { font-weight: 700; color: var(--teal); } .tb-result .wrong { font-weight: 700; color: var(--crimson); }
.tb-result .warn { background: #fff4d6; padding: .5rem .7rem; }
.tb-result table, .tb-quality table { width: 100%; border: 0 !important; border-collapse: collapse; font-size: 1rem; font-variant-numeric: tabular-nums; }
.tb-result thead, .tb-result tbody, .tb-result tr, .tb-quality thead, .tb-quality tbody, .tb-quality tr { border: 0 !important; }
.tb-result th, .tb-result td, .tb-quality th, .tb-quality td { padding: .4rem .3rem !important; border: 0 !important; border-bottom: 1px solid #b9c6d6 !important;
  text-align: right !important; color: var(--ink) !important; background: none !important; }
.tb-result th:first-child, .tb-quality th:first-child { text-align: left !important; }
.tb-result thead th, .tb-result tbody th, .tb-quality thead th, .tb-quality tbody th { font-weight: 400; }
.tb-result .truth th, .tb-result .truth td { font-weight: 700; }
.tb-result .note { margin: .9rem 0 0; font-size: 1rem; }
.tb-page span, .tb-page .info, .tb-page .wrap { color: var(--ink) !important; }
footer, button[aria-label="Share"] { display: none !important; }
@media (max-width: 600px) { .tb-result { padding: .9rem .8rem; } .tb-result table, .tb-quality table { font-size: .88rem; } .tb-title { font-size: 1.6rem; } }
.tb-section { font-size: 1.35rem; font-weight: 700; color: var(--film); margin: 1.2rem 0 .1rem; }
"""


def build(pred, clf=None, samples=None, report: dict | None = None, note: str = "", classical_name: str = "", explain: bool = True):
    """The Gradio page (not launched)."""
    import gradio as gr

    style = {"css": CSS, "theme": gr.themes.Base(primary_hue="blue", radius_size="none")}
    here = {k: v for k, v in style.items() if k in inspect.signature(gr.Blocks.__init__).parameters}
    with gr.Blocks(title="Tuberculosis X-ray reader", **here) as page:
        contents(page, pred, clf, samples, report, note, classical_name, explain)
        page.load(None, None, None, js="() => document.body.classList.remove('dark')")
    page.dsip_launch = {k: v for k, v in style.items() if k not in here}
    return page


def contents(page, pred, clf=None, samples=None, report: dict | None = None, note: str = "", classical_name: str = "", explain: bool = True) -> None:
    """Add the demo's components and events to ``page`` (a gr.Blocks being built, e.g. inside a tab)."""
    import gradio as gr

    samples = samples or []
    cache: dict[int, CxrAnalysis] = {}
    classical_t = float(getattr(clf, "threshold", 0.5)) if clf is not None else 0.5

    def sample(i: int) -> CxrAnalysis:
        if i not in cache:
            from dsip.tb import load_gray8

            path, label, source = samples[i]
            cache[i] = analyse(load_gray8(path, MAX_SIDE), pred, clf, label, source, explain)
        return cache[i]

    def show(a: CxrAnalysis | None, t: float):
        if a is None:
            return '<div class="tb-result"><p>Choose an example or upload a chest X-ray to start.</p></div>'
        return result_html(a, t, classical_name, classical_t, note)

    def open_analysis(a: CxrAnalysis | None, t: float):
        if a is None:
            return None, None, show(None, t), None, "", []
        return a, a.lungs, show(a, t), a.heat, heat_note(a), a.steps

    def on_upload(image, t):
        return open_analysis(None if image is None else analyse(as_cxr(image), pred, clf, explain=explain), t)

    def on_sample(t, evt: gr.SelectData):
        return open_analysis(sample(evt.index), t)

    on_sample.__annotations__["evt"] = gr.SelectData  # see smear_demo: Gradio can't resolve string hints

    def on_load(t):
        return open_analysis(sample(0) if samples else None, t)

    with gr.Column(elem_classes="tb-page"):
        state = gr.State(None)
        gr.HTML(
            '<h1 class="tb-title">Looking for tuberculosis in a chest X-ray</h1>'
            '<p class="tb-lead">The program finds the lungs, prepares the image the way the model was trained, and '
            "gives a TB score. Student project: not for diagnosing patients.</p>"
        )
        with gr.Row():
            with gr.Column(scale=3, min_width=420):
                xray = gr.Image(label="X-ray", interactive=False)
                upload = gr.Image(label="Upload a frontal chest X-ray", type="numpy", sources=["upload"], image_mode=None, height=150)
            with gr.Column(scale=2, min_width=340):
                answer = gr.HTML()
                threshold = gr.Slider(
                    0.01, 0.99, value=round(float(getattr(pred, "threshold", 0.5)), 2), step=0.01, label="TB score needed to call TB",
                    info="Lower catches more TB but raises more false alarms (screening would use a low cut-off)",
                )  # fmt: skip
                if samples:
                    examples = gr.Gallery(
                        [str(p) for p, _, _ in samples], label="Example X-rays", columns=3,
                        height=340, allow_preview=False, object_fit="cover", interactive=False,
                    )  # fmt: skip
        gr.HTML('<h2 class="tb-section">Where the score comes from</h2>'
                '<p class="tb-lead">Brighter = the TB score drops more when that part of the image is hidden.</p>')  # fmt: skip
        heat = gr.Image(show_label=False, interactive=False, height=420, visible=explain)
        heat_text = gr.HTML()
        gr.HTML('<h2 class="tb-section">How the program gets there</h2>')
        steps = gr.Gallery(show_label=False, columns=5, height=360, object_fit="contain", interactive=False)
        gr.HTML('<h2 class="tb-section">How good is this model?</h2>')
        gr.HTML(quality_html(report))

        everything = [state, xray, answer, heat, heat_text, steps]
        upload.upload(on_upload, [upload, threshold], everything)
        if samples:
            examples.select(on_sample, threshold, everything)
        threshold.release(show, [state, threshold], answer)
        page.load(on_load, threshold, everything)


def load_models(run=None, config=None, classical=None, samples=None):
    """(YOLO predictor, classical model or None, example X-rays, test report, classical name) for the demo."""
    from dsip.config import resolve_run
    from dsip.predict import Predictor

    run_dir, cfg = resolve_run(str(run) if run else None, str(config) if config else None)
    if cfg.task != "classify":
        raise ValueError(f"{run_dir} is a {cfg.task} run; the TB demo needs a classifier (e.g. configs/tb_nlm.yaml)")
    pred = Predictor(cfg, run_dir)
    clf, name = None, ""
    if classical:
        from dsip.classical import ClassicalModel
        from dsip.smear_demo import METHOD_NAMES

        clf = ClassicalModel(classical)
        if clf.cfg.preprocess != cfg.preprocess:
            print("NOTE: the classical model was trained with different preprocessing than the YOLO run")
        name = METHOD_NAMES.get(clf.kind, clf.kind)
    return pred, clf, load_samples(samples), load_report(run_dir), name


def tb_demo(
    run: str | Path | None = None,
    config: str | Path | None = None,
    classical: str | Path | None = None,
    samples: str | Path | None = None,
    note: str = "",
    explain: bool = True,
    share: bool = False,
    port: int = 7860,
) -> None:
    try:
        import gradio  # noqa: F401
    except ImportError as e:
        raise ImportError('The demo needs gradio: pip install -e ".[demo]"') from e
    from dsip.smear_demo import SHARE_WARNING

    if share:
        print(SHARE_WARNING)
    pred, clf, examples, report, name = load_models(run, config, classical, samples)
    page = build(pred, clf, examples, report, note, name, explain)
    page.launch(
        share=share,
        server_name="127.0.0.1",
        server_port=port,
        max_file_size="20mb",
        show_error=True,
        allowed_paths=[str(Path(samples).resolve())] if samples else None,
        **page.dsip_launch,
    )
