"""Train a model on a prepared dataset with Ultralytics YOLO (classification or detection)."""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

from dsip.config import RUN_CONFIG_NAME, Config


def data_arg(cfg: Config) -> str:
    out = cfg.output
    if cfg.task == "classify":
        if not (out / "train").exists():
            raise FileNotFoundError(f"{out}/train not found. Run `dsip prepare` first.")
        return str(out.resolve())
    y = out / "data.yaml"
    if not y.exists():
        raise FileNotFoundError(f"{y} not found. Run `dsip prepare` first.")
    return str(y.resolve())


def add_time_budget(model, minutes: float) -> None:
    """Stop training after the epoch during which ``minutes`` of wall time have passed.

    Ultralytics' own ``time:`` setting does not do this: it re-estimates the number of epochs
    to FILL the time, so a model that stopped improving early would keep training (and keep
    using GPU quota). Early stopping (``patience``) still applies; this is only a ceiling."""
    start = time.time()

    def check(trainer) -> None:
        elapsed = (time.time() - start) / 60
        if elapsed > minutes and not trainer.stop:
            print(f"\nTime budget reached ({elapsed:.1f} of {minutes:g} min): stopping after epoch {trainer.epoch + 1}")
            trainer.stop = True

    model.add_callback("on_fit_epoch_end", check)


def train(cfg: Config, run_name: str | None = None, **overrides) -> Path:
    from ultralytics import YOLO

    params = {
        "epochs": 30,
        "imgsz": cfg.imgsz,
        "batch": 32 if cfg.task == "classify" else 16,
        "patience": 10,
        "seed": cfg.seed,
        "plots": True,
    }
    params.update(cfg.train)
    params.update({k: v for k, v in overrides.items() if v is not None})
    if params.get("time"):
        raise ValueError(
            "Don't use `time:` - Ultralytics then trains until the time is used up. "
            "Use `max_minutes:` (a ceiling) in the config's train: section instead."
        )
    budget = params.pop("max_minutes", None)
    run_name = run_name or datetime.now().strftime("%Y%m%d-%H%M%S")

    print(f"Training '{cfg.name}' ({cfg.task}) from {cfg.model}")
    print(f"Params: {params}")
    model = YOLO(cfg.model)
    if budget:
        add_time_budget(model, float(budget))
        print(f"Time budget: at most {float(budget):g} minutes of training")
    model.train(
        data=data_arg(cfg),
        project=str(cfg.runs_dir.resolve()),
        name=run_name,
        exist_ok=False,
        **params,
    )
    run_dir = Path(model.trainer.save_dir)
    cfg.to_yaml(run_dir / RUN_CONFIG_NAME)
    print(f"\nRun saved to {run_dir}")
    print(f"Best weights: {run_dir / 'weights' / 'best.pt'}")
    return run_dir
