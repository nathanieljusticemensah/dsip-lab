"""One web page for the whole lab: a tab per project (malaria smears, tuberculosis X-rays).

    pip install -e ".[demo]"
    dsip lab-demo \\
        --malaria-classical runs/malaria_bbbc041_cells/classical_rf_<time> --malaria-samples data/demo_smears \\
        --tb-run runs/tb_nlm/yolo --tb-classical runs/tb_nlm/classical_rf_<time> --tb-samples data/demo_cxr

Each tab is the project's own demo (``dsip smear-demo``, ``dsip tb-demo``), so they behave the
same as when run alone. Leave out a project's options to leave out its tab.
"""

from __future__ import annotations

import inspect
from pathlib import Path

from dsip import smear_demo, tb_demo


def build(malaria: dict | None = None, tb: dict | None = None):
    """The Gradio page (not launched). ``malaria`` / ``tb``: keyword arguments of the projects'
    ``contents`` functions (without ``page``); None leaves the tab out."""
    import gradio as gr

    if not malaria and not tb:
        raise ValueError("Nothing to show: give the malaria and/or the tuberculosis options")
    # each project's CSS is scoped to its own classes, so both fit on one page
    style = {"css": smear_demo.CSS + tb_demo.CSS, "theme": gr.themes.Base(primary_hue="blue", radius_size="none")}
    here = {k: v for k, v in style.items() if k in inspect.signature(gr.Blocks.__init__).parameters}
    with gr.Blocks(title="DSIP Lab: medical image demos", **here) as page:
        with gr.Tabs():
            if malaria:
                with gr.Tab("Malaria: blood smears"):
                    smear_demo.contents(page, **malaria)
            if tb:
                with gr.Tab("Tuberculosis: chest X-rays"):
                    tb_demo.contents(page, **tb)
        page.load(None, None, None, js="() => document.body.classList.remove('dark')")
    page.dsip_launch = {k: v for k, v in style.items() if k not in here}
    return page


def lab_demo(
    malaria_classical: str | Path | None = None,
    malaria_detector: str | Path | None = None,
    malaria_detector_config: str | Path | None = None,
    malaria_samples: str | Path | None = None,
    malaria_note: str = "",
    tb_run: str | Path | None = None,
    tb_config: str | Path | None = None,
    tb_classical: str | Path | None = None,
    tb_samples: str | Path | None = None,
    tb_note: str = "",
    explain: bool = True,
    share: bool = False,
    port: int = 7860,
) -> None:
    try:
        import gradio  # noqa: F401
    except ImportError as e:
        raise ImportError('The demo needs gradio: pip install -e ".[demo]"') from e
    if not malaria_classical and not (tb_run or tb_config):
        raise ValueError("Give --malaria-classical and/or --tb-run (or --tb-config)")
    if share:
        print(smear_demo.SHARE_WARNING)
    malaria = tb = None
    if malaria_classical:
        clf, det, examples, method = smear_demo.load_models(malaria_classical, malaria_detector, malaria_detector_config, malaria_samples)
        malaria = {"clf": clf, "det": det, "samples": examples, "note": malaria_note, "method": method}
    if tb_run or tb_config:
        pred, clf, examples, report, name = tb_demo.load_models(tb_run, tb_config, tb_classical, tb_samples)
        tb = {"pred": pred, "clf": clf, "samples": examples, "report": report, "note": tb_note, "classical_name": name, "explain": explain}
    page = build(malaria, tb)
    page.launch(
        share=share,
        server_name="127.0.0.1",
        server_port=port,
        max_file_size="20mb",
        show_error=True,
        allowed_paths=[str(Path(p).resolve()) for p in (malaria_samples, tb_samples) if p] or None,
        **page.dsip_launch,
    )
