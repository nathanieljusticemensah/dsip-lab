"""Command line interface. Run `python -m dsip --help` (or `dsip --help` once installed)."""

from __future__ import annotations

import argparse
import sys


def _add_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--run", help="Run directory (e.g. runs/malaria_cells/20261114-101500)")
    p.add_argument("--config", "-c", help="Config file; uses its most recent run if --run is not given")


def compare(runs_dir: str, out: str | None = None) -> list[dict]:
    """Collect eval_test/metrics.json from every run into one table."""
    import csv
    import json
    from pathlib import Path

    rows = []
    for f in sorted(Path(runs_dir).glob("*/*/eval_*/metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        at = m.get("at_threshold", {})
        rows.append(
            {
                "run": f"{f.parts[-4]}/{f.parts[-3]}",
                "split": m.get("split", ""),
                "accuracy": m.get("accuracy"),
                "balanced_acc": m.get("balanced_accuracy"),
                "auc": m.get("roc_auc", m.get("roc_auc_macro_ovr")),
                "sensitivity": at.get("sensitivity"),
                "specificity": at.get("specificity"),
                "mAP50": m.get("mAP50"),
            }
        )
    if not rows:
        print(f"No evaluated runs found in {runs_dir}/")
        return rows
    cols = [c for c in rows[0] if any(r[c] is not None for r in rows)]

    def fmt(v):
        return f"{v:.4f}" if isinstance(v, float) else ("-" if v is None else str(v))

    width = max(len(r["run"]) for r in rows) + 2
    print("".join(c.ljust(width if c == "run" else 14) for c in cols))
    for r in rows:
        print("".join(fmt(r[c]).ljust(width if c == "run" else 14) for c in cols))
    if out:
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved {out}")
    return rows


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="dsip", description="Medical image model training toolkit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("ops", help="List available preprocessing operations")

    p = sub.add_parser("preview", help="Save a figure of the preprocessing pipeline on sample images")
    p.add_argument("--config", "-c", required=True)
    p.add_argument("--source", help="Override data.source")
    p.add_argument("-n", type=int, default=4, help="Number of sample images")
    p.add_argument("--images", nargs="*", help="Specific images to use instead of random samples")
    p.add_argument("--spectrum", action="store_true", help="Also show Fourier magnitude spectra")
    p.add_argument("--out", help="Output PNG path")

    p = sub.add_parser("prepare", help="Split + preprocess the raw dataset")
    p.add_argument("--config", "-c", required=True)
    p.add_argument("--source", help="Override data.source (where you downloaded the dataset)")
    p.add_argument("--overwrite", action="store_true", help="Rebuild if output already exists")
    p.add_argument("--workers", type=int, default=8)

    p = sub.add_parser("train", help="Train a model")
    p.add_argument("--config", "-c", required=True)
    p.add_argument("--name", help="Run name (default: timestamp)")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--imgsz", type=int)
    p.add_argument("--device", help="e.g. 0 for first GPU, cpu, mps")
    p.add_argument("--workers", type=int, help="Data-loading processes (lower it, e.g. 2, if you run out of RAM)")
    p.add_argument("--fraction", type=float, help="Train on this fraction of the training set, e.g. 0.3 for a quick run")
    p.add_argument("--model", help="Override model weights, e.g. yolo11s-cls.pt")
    p.add_argument("--no-eval", action="store_true", help="Skip test-set evaluation after training")

    p = sub.add_parser("evaluate", help="Evaluate on the test split (metrics + plots)")
    _add_run_args(p)
    p.add_argument("--split", default="test", choices=["test", "val"])
    p.add_argument("--threshold", type=float, default=0.5, help="Decision threshold for the positive class")
    p.add_argument("--target-sensitivity", type=float, default=0.95)

    p = sub.add_parser("predict", help="Predict on new images / folders")
    _add_run_args(p)
    p.add_argument("inputs", nargs="+")
    p.add_argument("--out")
    p.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    p.add_argument("--threshold", type=float, default=0.5, help="Classification threshold for positive class")

    p = sub.add_parser("compare", help="Table of test metrics for all trained runs")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--out", help="Also save the table as CSV")

    p = sub.add_parser("export", help="Export weights (onnx, tflite, torchscript, ...)")
    _add_run_args(p)
    p.add_argument("--format", default="onnx")

    p = sub.add_parser("demo", help="Launch a Gradio web demo")
    _add_run_args(p)
    p.add_argument("--share", action="store_true", help="Create a public link (e.g. from Colab)")
    p.add_argument("--port", type=int, default=7860)

    # ---- classical image processing (malaria project) ----
    p = sub.add_parser("convert-bbbc041", help="Convert the BBBC041 malaria dataset to YOLO format + cell crops")
    p.add_argument("--src", required=True, help="Unzipped BBBC041 folder (contains training.json, test.json, images/)")
    p.add_argument("--out", default="data/raw/bbbc041_yolo")
    p.add_argument("--scheme", default="simple", choices=["simple", "stages"], help="simple: rbc/parasitized/wbc")
    p.add_argument("--val", type=float, default=0.15, help="Fraction of training images used for validation")
    p.add_argument("--cells-out", help="Folder for the single-cell crops (default: bbbc041_cells next to --out)")
    p.add_argument("--no-cells", action="store_true", help="Skip writing single-cell crops")
    p.add_argument("--limit", type=int, help="Only convert N training images (quick test)")
    p.add_argument("--normalise", action="store_true", help="Cut the cell crops from colour-normalised smears (see dsip/stain.py)")
    p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("segment", help="Classical cell segmentation (Otsu + watershed): count cells, save figures")
    p.add_argument("inputs", nargs="+", help="Images or folders of whole smear images")
    p.add_argument("--out", default="figures/segmentation")
    p.add_argument("--signal", default="green", choices=["green", "saturation"])
    p.add_argument("--split-depth", type=float, help="h-maxima depth as a fraction of cell radius (default 0.1; lower = split more)")
    p.add_argument("--min-area", type=float, help="Smallest object kept, in pixels")
    p.add_argument("--keep-border", action="store_true", help="Keep cells that touch the image edge")

    p = sub.add_parser("classical", help="Train SVM / Random Forest on hand-crafted features (same splits as YOLO)")
    p.add_argument("--config", "-c", required=True)
    p.add_argument("--models", nargs="+", default=["svm", "rf"], choices=["svm", "rf"])
    p.add_argument("--max-train", type=int, help="Use at most N training images (faster SVM)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--threshold", type=float, help="Score above which a cell is positive (default: best F1 on val)")

    p = sub.add_parser("parasitaemia", help="Estimate %% infected cells per smear: classical vs detector vs truth")
    p.add_argument("--data", default="data/raw/bbbc041_yolo", help="Output folder of convert-bbbc041")
    p.add_argument("--split", default="test", choices=["test", "valid"])
    p.add_argument("--classical", help="Run folder of `dsip classical` (classical_svm_... or classical_rf_...)")
    p.add_argument("--detector", help="Detector run folder")
    p.add_argument("--detector-config", help="Detector config; uses its latest run")
    p.add_argument("--out")
    p.add_argument("--threshold", type=float, help="Classical: score above which a cell is infected (default: the model's own)")
    p.add_argument("--conf", type=float, default=0.25, help="Detector confidence threshold")
    p.add_argument("--limit", type=int, help="Only use N images (quick test)")
    p.add_argument("--split-depth", type=float, help="Segmentation h-maxima depth (fraction of cell radius)")

    # ---- tuberculosis chest X-rays ----
    p = sub.add_parser("convert-tb", help="Clean the Kaggle TB chest X-ray database: greyscale, de-duplicate, sort by source")
    p.add_argument("--src", required=True, help="Unzipped TB_Chest_Radiography_Database folder (with the .metadata.xlsx files)")
    p.add_argument("--out", default="data/raw/tb_clean")
    p.add_argument("--corr", type=float, default=0.98, help="Thumbnail correlation above which two images count as duplicates")
    p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("convert-nlm", help="Clean the ORIGINAL NLM Shenzhen/Montgomery X-rays (label in the file name)")
    p.add_argument("--src", nargs="+", required=True, help="Folder(s) with CHNCXR_*_[01].png / MCUCXR_*_[01].png")
    p.add_argument("--out", default="data/raw/nlm_clean")
    p.add_argument("--max-side", type=int, default=1024, help="Shrink so the longest side is at most this")
    p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("trace-test", help="Can the label be read from file-processing traces alone? (shortcut check)")
    p.add_argument("root", help="Cleaned <source>/<label>/ folder (convert-tb / convert-nlm output) or a prepare output")
    p.add_argument("--limit", type=float, default=0.70, help="AUC at or above which the test fails")
    p.add_argument("--strict", action="store_true", help="Exit with an error if the test fails")
    p.add_argument("--require", nargs="+", metavar="SOURCE", help="Pass/fail on these sources only (e.g. the external "
                   "test hospital); the others are still tested and reported")

    p = sub.add_parser("tb-report", help="Metrics of a trained run per image source (the nlm row is the honest one)")
    p.add_argument("run", help="Run folder (YOLO or classical) evaluated on the test split")

    p = sub.add_parser("smear-demo", help="Web demo on whole smears: outlined cells, parasitaemia, every step")
    p.add_argument("--classical", required=True, help="Run folder of `dsip classical`")
    p.add_argument("--detector", help="Detector run folder (optional)")
    p.add_argument("--detector-config", help="Detector config; uses its latest run (optional)")
    p.add_argument("--samples", help="Folder of example smears (with a ground_truth.csv to show the expert counts)")
    p.add_argument("--note", default="", help="Line shown under the result, e.g. how the model was trained")
    p.add_argument("--share", action="store_true", help="Create a public link")
    p.add_argument("--port", type=int, default=7860)

    p = sub.add_parser("lab-demo", help="One web page with a tab per project (malaria, tuberculosis)")
    p.add_argument("--malaria-classical", help="Malaria tab: run folder of `dsip classical` (cells)")
    p.add_argument("--malaria-detector", help="Malaria tab: detector run folder (optional)")
    p.add_argument("--malaria-detector-config", help="Malaria tab: detector config, uses its latest run (optional)")
    p.add_argument("--malaria-samples", help="Malaria tab: folder of example smears (with ground_truth.csv)")
    p.add_argument("--malaria-note", default="", help="Malaria tab: line shown under the result")
    p.add_argument("--tb-run", help="TB tab: YOLO classifier run folder (e.g. runs/tb_nlm/yolo)")
    p.add_argument("--tb-config", help="TB tab: config, uses its latest run when --tb-run is not given")
    p.add_argument("--tb-classical", help="TB tab: run folder of `dsip classical` to compare with (optional)")
    p.add_argument("--tb-samples", help="TB tab: folder of example X-rays (<hospital>/<label>/*.png)")
    p.add_argument("--tb-note", default="", help="TB tab: line shown under the result")
    p.add_argument("--no-explain", action="store_true", help="TB tab: skip the occlusion map")
    p.add_argument("--share", action="store_true", help="Create a public link")
    p.add_argument("--port", type=int, default=7860)

    p = sub.add_parser("tb-demo", help="Web demo on chest X-rays: TB score, lung crop, where the score comes from")
    p.add_argument("--run", help="YOLO classifier run folder (e.g. runs/tb_nlm/yolo)")
    p.add_argument("-c", "--config", help="Config; uses its latest run when --run is not given")
    p.add_argument("--classical", help="Run folder of `dsip classical` to compare with (optional)")
    p.add_argument("--samples", help="Folder of example X-rays (<hospital>/<label>/*.png shows the known answers)")
    p.add_argument("--note", default="", help="Line shown under the result, e.g. how the model was trained")
    p.add_argument("--no-explain", action="store_true", help="Skip the occlusion map (faster on slow machines)")
    p.add_argument("--share", action="store_true", help="Create a public link")
    p.add_argument("--port", type=int, default=7860)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from dsip.config import load_config, resolve_run, weights_path

    if args.cmd == "ops":
        from dsip.preprocess import describe_ops

        print(describe_ops())
    elif args.cmd == "preview":
        from dsip.preview import preview

        preview(load_config(args.config, args.source), n=args.n, out=args.out, spectrum=args.spectrum, images=args.images)
    elif args.cmd == "prepare":
        from dsip.prepare import prepare

        prepare(load_config(args.config, args.source), overwrite=args.overwrite, workers=args.workers)
    elif args.cmd == "train":
        from dsip.train import train

        cfg = load_config(args.config)
        if args.model:
            cfg.model = cfg.raw["model"] = args.model
        run_dir = train(
            cfg,
            run_name=args.name,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            workers=args.workers,
            fraction=args.fraction,
        )
        if not args.no_eval:
            from dsip.config import load_config as _lc
            from dsip.evaluate import evaluate

            evaluate(_lc(run_dir / "dsip_config.yaml"), run_dir)
    elif args.cmd == "evaluate":
        from dsip.evaluate import evaluate

        run_dir, cfg = resolve_run(args.run, args.config)
        evaluate(cfg, run_dir, split=args.split, threshold=args.threshold, target_sensitivity=args.target_sensitivity)
    elif args.cmd == "predict":
        from dsip.predict import predict

        run_dir, cfg = resolve_run(args.run, args.config)
        predict(cfg, run_dir, args.inputs, out_dir=args.out, conf=args.conf, threshold=args.threshold)
    elif args.cmd == "compare":
        compare(args.runs_dir, args.out)
    elif args.cmd == "export":
        from ultralytics import YOLO

        run_dir, cfg = resolve_run(args.run, args.config)
        path = YOLO(str(weights_path(run_dir))).export(format=args.format, imgsz=cfg.imgsz)
        print(f"Exported to {path}")
    elif args.cmd == "demo":
        from dsip.demo import demo

        run_dir, cfg = resolve_run(args.run, args.config)
        demo(cfg, run_dir, share=args.share, port=args.port)
    elif args.cmd == "convert-bbbc041":
        from dsip.bbbc041 import convert

        convert(
            args.src,
            args.out,
            scheme=args.scheme,
            val=args.val,
            cells=not args.no_cells,
            cells_out=args.cells_out,
            limit=args.limit,
            overwrite=args.overwrite,
            normalise=args.normalise,
        )
    elif args.cmd == "segment":
        from dsip.segment import segment_files

        kw = {k: v for k, v in {"split_depth": args.split_depth, "min_area": args.min_area}.items() if v is not None}
        segment_files(args.inputs, args.out, signal=args.signal, clear_border=not args.keep_border, **kw)
    elif args.cmd == "classical":
        from dsip.classical import train_classical

        train_classical(load_config(args.config), tuple(args.models), workers=args.workers, max_train=args.max_train, threshold=args.threshold)
    elif args.cmd == "convert-tb":
        from dsip.tb import convert as convert_tb

        convert_tb(args.src, args.out, corr=args.corr, overwrite=args.overwrite)
    elif args.cmd == "convert-nlm":
        from dsip.tb import convert_nlm

        convert_nlm(args.src, args.out, max_side=args.max_side, overwrite=args.overwrite)
    elif args.cmd == "trace-test":
        from dsip.tb import trace_test

        r = trace_test(args.root, limit=args.limit, require=args.require)
        if args.strict and not r["passed"]:
            return 1
    elif args.cmd == "tb-report":
        from dsip.tb import source_report

        source_report(args.run)
    elif args.cmd == "smear-demo":
        from dsip.smear_demo import smear_demo

        smear_demo(
            args.classical,
            detector=args.detector,
            detector_config=args.detector_config,
            samples=args.samples,
            note=args.note,
            share=args.share,
            port=args.port,
        )
    elif args.cmd == "lab-demo":
        from dsip.lab_demo import lab_demo

        lab_demo(
            malaria_classical=args.malaria_classical,
            malaria_detector=args.malaria_detector,
            malaria_detector_config=args.malaria_detector_config,
            malaria_samples=args.malaria_samples,
            malaria_note=args.malaria_note,
            tb_run=args.tb_run,
            tb_config=args.tb_config,
            tb_classical=args.tb_classical,
            tb_samples=args.tb_samples,
            tb_note=args.tb_note,
            explain=not args.no_explain,
            share=args.share,
            port=args.port,
        )
    elif args.cmd == "tb-demo":
        from dsip.tb_demo import tb_demo

        tb_demo(
            run=args.run,
            config=args.config,
            classical=args.classical,
            samples=args.samples,
            note=args.note,
            explain=not args.no_explain,
            share=args.share,
            port=args.port,
        )
    elif args.cmd == "parasitaemia":
        from dsip.parasitaemia import run

        run(
            args.data,
            split=args.split,
            classical=args.classical,
            detector=args.detector,
            detector_config=args.detector_config,
            out=args.out,
            threshold=args.threshold,
            conf=args.conf,
            limit=args.limit,
            segment_kwargs={"split_depth": args.split_depth} if args.split_depth else None,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
