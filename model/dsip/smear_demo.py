"""Web demo for whole blood smears: outlines every cell, marks the ones that look infected,
estimates the parasitaemia and shows each image-processing step that led there.

    pip install -e ".[demo]"
    dsip smear-demo --classical runs/malaria_bbbc041_cells/classical_rf_<time> \\
        --samples data/demo_smears [--detector-config configs/malaria_detection.yaml]

``--samples`` is a folder of smear images to offer as examples. If it also holds a
ground_truth.csv (as written by ``dsip convert-bbbc041``), the expert count is shown next to
the estimate, so the audience can see how far off it is.
"""

from __future__ import annotations

import base64
import csv
import html
import inspect
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from dsip.parasitaemia import INFECTED_NAMES, UNINFECTED_NAMES, _par
from dsip.preprocess import IMAGE_EXTENSIONS, load_image, to_bgr_uint8
from dsip.segment import Segmentation, segment_cells, step_images

MAX_SIDE = 2400  # shrink larger uploads so one image can't stall the demo
HEALTHY = (121, 127, 47)  # BGR teal
INFECTED = (70, 16, 200)  # BGR crimson
METHOD_NAMES = {"svm": "SVM", "rf": "Random Forest"}


@dataclass
class Analysis:
    image: np.ndarray  # BGR
    seg: Segmentation
    crops: list[np.ndarray]
    scores: np.ndarray
    steps: list[tuple[np.ndarray, str]]  # (RGB, name), small enough to load quickly
    detector: dict | None = None
    truth: dict | None = None


def analyse(image: np.ndarray, clf, det=None, truth: dict | None = None) -> Analysis:
    """Run the classical pipeline (and the detector, if given) on one BGR smear."""
    scale = MAX_SIDE / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    seg = segment_cells(image, keep_steps=True)
    crops = clf.cell_crops(image, seg.cells)
    scores = clf.positive_scores(crops)
    detected = None
    if det is not None:
        boxes, annotated = det.detect(det.preprocess(image))
        infected = sum(b["class"] in INFECTED_NAMES for b in boxes)
        total = infected + sum(b["class"] in UNINFECTED_NAMES for b in boxes)
        detected = {"infected": infected, "total": total, "image": annotated}
    small = min(1.0, 900 / max(image.shape[:2]))
    steps = [(cv2.resize(im, None, fx=small, fy=small, interpolation=cv2.INTER_AREA), name) for name, im in step_images(seg)]
    seg.steps = {}  # full-size arrays are no longer needed
    return Analysis(image, seg, crops, scores, steps, detected, truth)


def infected_order(a: Analysis, threshold: float) -> list[int]:
    """Indices of cells called infected, most certain first: cell number n in the picture is
    the n-th of these."""
    return [int(i) for i in np.argsort(-a.scores, kind="stable") if a.scores[i] >= threshold]


def overlay(a: Analysis, threshold: float) -> np.ndarray:
    """RGB smear: thin teal outline = not infected; thick crimson outline and number = infected."""
    out = a.image.copy()
    unit = max(1, round(max(out.shape[:2]) / 700))
    marked = {i: n for n, i in enumerate(infected_order(a, threshold), 1)}
    for i, c in enumerate(a.seg.cells):
        contours, _ = cv2.findContours(
            c.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(c.x1, c.y1)
        )
        if i in marked:
            cv2.drawContours(out, contours, -1, (255, 255, 255), 5 * unit)
            cv2.drawContours(out, contours, -1, INFECTED, 3 * unit)
        else:
            cv2.drawContours(out, contours, -1, HEALTHY, unit)
    for i, n in marked.items():  # numbers last, so no outline covers them
        c = a.seg.cells[i]
        scale, thick = 0.55 * unit, max(1, round(1.2 * unit))
        (w, h), _ = cv2.getTextSize(str(n), cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        pad = 3 * unit
        x = min(max(c.x1, 0), out.shape[1] - w - 2 * pad)
        y = max(c.y1, h + 2 * pad)
        cv2.rectangle(out, (x, y - h - 2 * pad), (x + w + 2 * pad, y), INFECTED, -1)
        cv2.putText(out, str(n), (x + pad, y - pad), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def _percent(infected: int, total: int) -> str:
    return f"{_par(infected, total):.1f}%"


def result_html(a: Analysis, threshold: float, method: str, note: str = "") -> str:
    total, infected = a.seg.count, len(infected_order(a, threshold))
    if total == 0:
        return (
            '<div class="result"><p class="answer">No cells found</p>'
            "<p>Use a microscope photo of a stained thin blood smear, in focus, with a pale background.</p></div>"
        )
    rows = [(f"Classical, {method}", infected, total)]
    if a.detector:
        rows.append(("YOLO detector", a.detector["infected"], a.detector["total"]))
    if a.truth:
        rows.append(("Expert count", int(a.truth["infected"]), int(a.truth["rbc_total"])))
    verb = "looks" if infected == 1 else "look"
    body = "".join(
        f'<tr{" class=truth" if name == "Expert count" else ""}><th scope="row">{html.escape(name)}</th>'
        f"<td>{i}</td><td>{t}</td><td>{_percent(i, t)}</td></tr>"
        for name, i, t in rows
    )
    return (
        f'<div class="result"><p class="answer">{infected} of {total} cells {verb} infected</p>'
        f"<p>Estimated parasitaemia <strong>{_percent(infected, total)}</strong></p>"
        '<table><thead><tr><th scope="col">Method</th><th scope="col">Infected</th><th scope="col">Red cells</th>'
        f'<th scope="col">Parasitaemia</th></tr></thead><tbody>{body}</tbody></table>'
        + (f'<p class="note">{html.escape(note)}</p>' if note else "")
        + "</div>"
    )


def suspects_html(a: Analysis, threshold: float, limit: int = 24) -> str:
    """The cells called infected, numbered as in the picture."""
    order = infected_order(a, threshold)
    if not order:
        return '<p class="page-lead">No cell reaches this score.</p>'
    tiles = []
    for n, i in enumerate(order[:limit], 1):
        ok, png = cv2.imencode(".png", a.crops[i])
        src = base64.b64encode(png.tobytes()).decode() if ok else ""
        tiles.append(
            f'<figure><img alt="Cell {n}" src="data:image/png;base64,{src}">'
            f"<figcaption><strong>{n}</strong> score {a.scores[i]:.2f}</figcaption></figure>"
        )
    more = f'<p class="page-lead">and {len(order) - limit} more</p>' if len(order) > limit else ""
    return f'<div class="cells">{"".join(tiles)}</div>{more}'


def load_samples(folder: str | Path | None) -> list[tuple[Path, dict | None]]:
    """Example smears, with their ground-truth row when the folder has a ground_truth.csv.
    The most infected (by expert count) come first, so the demo opens on one worth showing."""
    if not folder:
        return []
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Samples folder not found: {folder}")
    truth = {}
    if (folder / "ground_truth.csv").exists():
        with open(folder / "ground_truth.csv", encoding="utf-8") as f:
            truth = {r["image"]: r for r in csv.DictReader(f)}
    found = [(f, truth.get(f.stem)) for f in sorted(folder.iterdir()) if f.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(found, key=lambda s: -int(s[1]["infected"]) if s[1] else 1)


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&display=swap');
.gradio-container, .gradio-container button, .gradio-container input {
  font-family: 'Atkinson Hyperlegible', Verdana, sans-serif !important; }
.gradio-container { --ink: #2a1840; --giemsa: #5a2a82; --eosin: #f6dfe8; --crimson: #c81046; --teal: #2f7f79;
  --block-info-text-color: var(--ink); --body-text-color-subdued: var(--ink); background: #e9ecf1 !important; color: var(--ink); max-width: 1480px !important; }
.page-title { font-size: 2.1rem; line-height: 1.15; font-weight: 700; margin: .4rem 0 .3rem; color: var(--giemsa); }
.page-lead, .key { font-size: 1.05rem; color: var(--ink); max-width: 70ch; margin: 0; }
.key { padding: .3rem 0; }
.key b { display: inline-block; width: 1.1em; height: 1.1em; border-radius: 50%; vertical-align: -.18em; background: #fff; }
.key .i { border: 4px solid var(--crimson); } .key .h { border: 2px solid var(--teal); margin-left: 1.2rem; }
.result { background: var(--eosin); border-left: 8px solid var(--giemsa); padding: 1.1rem 1.3rem; color: var(--ink); }
.result p { margin: 0 0 .7rem; font-size: 1.1rem; color: var(--ink); }
.result .answer { font-size: 1.9rem; line-height: 1.15; font-weight: 700; }
.result table { width: 100%; border: 0 !important; border-collapse: collapse; font-size: 1rem; font-variant-numeric: tabular-nums; }
.result thead, .result tbody, .result tr { border: 0 !important; }
.result th, .result td { padding: .4rem .3rem !important; border: 0 !important; border-bottom: 1px solid #cf9fb7 !important;
  text-align: right !important; color: var(--ink) !important; background: none !important; }
.result th:first-child { text-align: left !important; } .result thead th, .result tbody th { font-weight: 400; }
.result .truth th, .result .truth td { font-weight: 700; }
.result .note { margin: .9rem 0 0; font-size: 1rem; }
.cells { display: flex; flex-wrap: wrap; gap: .8rem; }
.cells figure { margin: 0; width: 120px; } .cells figcaption { font-size: 1rem; color: var(--ink); padding-top: .2rem; }
.cells img { width: 120px; height: 120px; object-fit: contain; background: #000; margin: 0 !important; }
.gradio-container span, .gradio-container .info, .gradio-container .wrap { color: var(--ink) !important; }
footer, button[aria-label="Share"] { display: none !important; }
@media (max-width: 600px) { .result { padding: .9rem .8rem; } .result table { font-size: .88rem; } .page-title { font-size: 1.6rem; } }
.section { font-size: 1.35rem; font-weight: 700; color: var(--giemsa); margin: 1.2rem 0 .1rem; }
"""


def build(clf, det=None, samples: list[tuple[Path, dict | None]] | None = None, note: str = "", method: str = ""):
    """The Gradio page (not launched)."""
    import gradio as gr

    # Gradio 6 takes css/theme in launch(); older versions take them here
    style = {"css": CSS, "theme": gr.themes.Base(primary_hue="purple", radius_size="none")}
    here = {k: v for k, v in style.items() if k in inspect.signature(gr.Blocks.__init__).parameters}
    with gr.Blocks(title="Malaria smear reader", **here) as page:
        contents(page, clf, det, samples, note, method)
        # the palette is light; don't let the viewer's dark mode repaint half of it
        page.load(None, None, None, js="() => document.body.classList.remove('dark')")
    page.dsip_launch = {k: v for k, v in style.items() if k not in here}
    return page


def contents(page, clf, det=None, samples: list[tuple[Path, dict | None]] | None = None, note: str = "", method: str = "") -> None:
    """Add the demo's components and events to ``page`` (a gr.Blocks being built, e.g. inside a tab)."""
    import gradio as gr

    samples = samples or []
    cache: dict[int, Analysis] = {}

    def sample(i: int) -> Analysis:
        if i not in cache:
            path, truth = samples[i]
            cache[i] = analyse(load_image(path), clf, det, truth)
        return cache[i]

    def show(a: Analysis | None, t: float):
        if a is None:
            return None, '<div class="result"><p>Choose an example or upload a smear to start.</p></div>', ""
        return overlay(a, t), result_html(a, t, method, note), suspects_html(a, t)

    def open_analysis(a: Analysis | None, t: float):
        detector = cv2.cvtColor(a.detector["image"], cv2.COLOR_BGR2RGB) if a and a.detector else None
        return (a, *show(a, t), a.steps if a else [], detector)

    def on_upload(image, t):
        if image is None:
            return open_analysis(None, t)
        bgr = to_bgr_uint8(cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.ndim == 3 else image)
        return open_analysis(analyse(bgr, clf, det), t)

    def on_sample(t, evt: gr.SelectData):
        return open_analysis(sample(evt.index), t)

    # `from __future__ import annotations` makes the hint a string, which Gradio can't resolve
    on_sample.__annotations__["evt"] = gr.SelectData

    def on_load(t):
        return open_analysis(sample(0) if samples else None, t)

    state = gr.State(None)
    gr.HTML(
        '<h1 class="page-title">Counting infected cells in a blood smear</h1>'
        '<p class="page-lead">The program finds every cell in a microscope photo and marks the ones that look '
        "infected with malaria. Student project: not for diagnosing patients.</p>"
    )
    with gr.Row():
        with gr.Column(scale=3, min_width=420):
            result_img = gr.Image(label="Cells found", interactive=False)
            gr.HTML('<p class="key"><b class="i"></b> Looks infected, numbered <b class="h"></b> Not infected</p>')
            upload = gr.Image(label="Upload a smear", type="numpy", sources=["upload"], height=150)
        with gr.Column(scale=2, min_width=340):
            answer = gr.HTML()
            threshold = gr.Slider(
                0.01, 0.99, value=round(getattr(clf, "threshold", 0.5), 2), step=0.01, label="Score needed to call a cell infected",
                info="Lower finds more infected cells but raises more false alarms",
            )  # fmt: skip
            if samples:
                examples = gr.Gallery(
                    [str(p) for p, _ in samples], label="Example smears", columns=3,
                    height=340, allow_preview=False, object_fit="cover", interactive=False,
                )  # fmt: skip
    gr.HTML('<h2 class="section">Cells that look infected</h2>')
    cells = gr.HTML()
    gr.HTML('<h2 class="section">How the program gets there</h2>')
    steps = gr.Gallery(show_label=False, columns=4, height=660, object_fit="contain", interactive=False)
    detector_img = gr.Image(label="YOLO detector", interactive=False, visible=det is not None)

    views = [result_img, answer, cells]
    everything = [state, *views, steps, detector_img]
    upload.upload(on_upload, [upload, threshold], everything)
    if samples:
        examples.select(on_sample, threshold, everything)
    threshold.release(show, [state, threshold], views)
    page.load(on_load, threshold, everything)


SHARE_WARNING = (
    "WARNING: --share creates a PUBLIC link: anyone who has it can use your demo. Only upload "
    "images you are allowed to share, never real patient images. Press Ctrl+C when you're done."
)


def load_models(classical, detector=None, detector_config=None, samples=None):
    """(classical model, detector or None, example smears, method name) for the demo."""
    from dsip.classical import ClassicalModel

    clf = ClassicalModel(classical)
    det = None
    if detector or detector_config:
        from dsip.config import resolve_run
        from dsip.predict import Predictor

        run_dir, cfg = resolve_run(str(detector) if detector else None, str(detector_config) if detector_config else None)
        det = Predictor(cfg, run_dir)
    return clf, det, load_samples(samples), METHOD_NAMES.get(clf.kind, clf.kind)


def smear_demo(
    classical: str | Path,
    detector: str | Path | None = None,
    detector_config: str | Path | None = None,
    samples: str | Path | None = None,
    note: str = "",
    share: bool = False,
    port: int = 7860,
) -> None:
    try:
        import gradio  # noqa: F401
    except ImportError as e:
        raise ImportError('The demo needs gradio: pip install -e ".[demo]"') from e
    if share:
        print(SHARE_WARNING)
    clf, det, examples, method = load_models(classical, detector, detector_config, samples)
    page = build(clf, det, examples, note, method)
    page.launch(
        share=share,
        server_name="127.0.0.1",
        server_port=port,
        max_file_size="20mb",
        show_error=True,
        allowed_paths=[str(Path(samples).resolve())] if samples else None,
        **page.dsip_launch,
    )
