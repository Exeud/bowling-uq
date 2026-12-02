"""Config-driven emulator training and prediction export (WP4).

Each run trains one model on one task/split/seed, early-stops on the validation designs, and writes
validation/test predictions plus provenance under ``<out>/<name>/<run>``. Splits are always by
``design_id``, so repeats of one design point never straddle train, validation and test.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from bowling_uq import data
from bowling_uq.losses import mixture_nll
from bowling_uq.models import MODELS, Categorical, GaussianMixture, make_model
from bowling_uq.schema import SchemaError
from bowling_uq.seeding import seed_everything

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_KEYS = {"name", "dataset", "out", "tasks", "models", "splits", "n_train", "seeds", "hparams"}


@dataclass
class TrainConfig:
    name: str
    dataset: str
    out: str
    tasks: list[str]
    models: list[str]
    splits: list[dict[str, Any]]
    n_train: list[int | None]
    seeds: list[int]
    hparams: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> TrainConfig:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        unknown = set(raw) - CONFIG_KEYS
        if unknown:
            raise SchemaError(f"{path}: unknown config key(s) {sorted(unknown)}")
        missing = CONFIG_KEYS - {"hparams"} - set(raw)
        if missing:
            raise SchemaError(f"{path}: missing config key(s) {sorted(missing)}")
        cfg = cls(**{**raw, "hparams": raw.get("hparams", {})})
        cfg.validate(path)
        return cfg

    def validate(self, path: str | Path) -> None:
        if not self.name or any(c in self.name for c in ("/", "\\", " ")):
            raise SchemaError(f"{path}: name must be a plain folder name")
        if not set(self.tasks) <= {"A", "B"}:
            raise SchemaError(f"{path}: tasks must be a subset of ['A', 'B']")
        unknown_models = set(self.models) - set(MODELS)
        if unknown_models:
            raise SchemaError(f"{path}: unknown model(s) {sorted(unknown_models)}")
        for split in self.splits:
            kind = split.get("kind")
            if kind == "iid":
                if set(split) != {"kind"}:
                    raise SchemaError(f"{path}: iid split must have only the kind key")
            elif kind == "ood":
                if set(split) != {"kind", "column", "threshold"}:
                    raise SchemaError(f"{path}: ood split needs exactly kind, column and threshold")
            else:
                raise SchemaError(f"{path}: unknown split kind {kind!r}")
        if any(n is not None and n < 1 for n in self.n_train):
            raise SchemaError(f"{path}: n_train entries must be positive or null")


def _git() -> tuple[str | None, bool]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
            ).stdout.strip()
        )
        return commit or None, dirty
    except (OSError, subprocess.SubprocessError):
        return None, False


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def _arrays(df: pd.DataFrame, task: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if task == "A":
        return data.task_a(df, return_run_ids=True)
    return data.task_b(df, return_run_ids=True)


def _val_loss(task: str, pred: GaussianMixture | Categorical, y: np.ndarray) -> float:
    if task == "A":
        assert isinstance(pred, GaussianMixture)
        loss = mixture_nll(
            torch.tensor(pred.mean, dtype=torch.float64),
            torch.tensor(pred.var, dtype=torch.float64),
            torch.tensor(y, dtype=torch.float64),
        )
        return float(loss.item())
    assert isinstance(pred, Categorical)
    p = torch.tensor(pred.probs, dtype=torch.float64)
    t = torch.tensor(y, dtype=torch.long)
    return float((-p[torch.arange(len(t)), t].log()).mean().item())


def _make_split(df: pd.DataFrame, spec: dict[str, Any], seed: int) -> data.Split:
    ids = df["design_id"].unique()
    if spec["kind"] == "iid":
        return data.split_iid(ids, seed)
    return data.split_ood(data.aggregate(df), spec["column"], float(spec["threshold"]), seed)


def _dataset_path(cfg: TrainConfig) -> Path:
    path = Path(cfg.dataset)
    return path if path.is_absolute() else REPO_ROOT / path


def _run_one(
    df: pd.DataFrame,
    manifest: dict[str, Any],
    commit: str | None,
    dirty: bool,
    cfg: TrainConfig,
    task: str,
    model_name: str,
    spec: dict[str, Any],
    n_train: int | None,
    seed: int,
    out_root: Path,
    force: bool,
) -> Path | None:
    """Train and write one run; return its directory, or ``None`` for an unsupported task."""
    seed_everything(seed)
    n_label = "all" if n_train is None else str(n_train)
    base_split = _make_split(df, spec, seed)
    split = data.subsample_train(base_split, n_train, seed)
    split.check()
    run_name = f"{task}_{model_name}_{base_split.name}_n{n_label}_s{seed}"
    if task not in MODELS[model_name].tasks:
        print(f"skip {run_name}: {model_name} does not support task {task}")
        return None
    model = make_model(model_name, task, **cfg.hparams.get(model_name, {}))
    run_dir = out_root / cfg.name / run_name
    if (run_dir / "meta.json").exists() and not force:
        print(f"skip {run_name}: existing meta.json")
        return run_dir

    parts = {}
    for part, ids in (("train", split.train), ("val", split.val), ("test", split.test)):
        rows = data.select(df, ids)
        X, y, design_id, run_id = _arrays(rows, task)
        parts[part] = {
            "ids": ids,
            "rows": rows,
            "X": X,
            "y": y,
            "design_id": design_id,
            "run_id": run_id,
        }
    info = model.fit(
        parts["train"]["X"],
        parts["train"]["y"],
        parts["val"]["X"],
        parts["val"]["y"],
        seed,
    )
    if "train_s" not in info:
        info["train_s"] = 0.0
    preds = {"val": model.predict(parts["val"]["X"])}
    val_loss = _val_loss(task, preds["val"], parts["val"]["y"])
    start = time.perf_counter()
    preds["test"] = model.predict(parts["test"]["X"])
    test_latency = (time.perf_counter() - start) / max(1, len(parts["test"]["X"])) * 1e6

    run_dir.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for part in ("val", "test"):
        pred = preds[part]
        arrays[f"{part}_design_id"] = parts[part]["design_id"]
        arrays[f"{part}_run_id"] = parts[part]["run_id"]
        arrays[f"{part}_X"] = parts[part]["X"]
        arrays[f"{part}_y"] = parts[part]["y"]
        if task == "A":
            arrays[f"{part}_mean"] = pred.mean
            arrays[f"{part}_var"] = pred.var
        else:
            arrays[f"{part}_probs"] = pred.probs
    np.savez(run_dir / "preds.npz", **arrays)
    split_text = json.dumps(split.to_dict(), indent=2) + "\n"
    (run_dir / "split.json").write_text(split_text, encoding="utf-8")
    dataset_path = _dataset_path(cfg)
    meta = {
        "name": cfg.name,
        "task": task,
        "model": model_name,
        "split": spec,
        "split_name": base_split.name,
        "n_train": n_train,
        "seed": seed,
        "hparams": cfg.hparams.get(model_name, {}),
        "bowling_uq_commit": commit,
        "bowling_uq_dirty": dirty,
        "dataset": {
            "path": str(dataset_path),
            "dataset_id": manifest.get("dataset_id"),
            "outputs_sha256": manifest.get("outputs_sha256"),
        },
        "parts": {
            part: {"design_ids": len(parts[part]["ids"]), "rows": len(parts[part]["y"])}
            for part in ("train", "val", "test")
        },
        "fit": info,
        "predict_latency_us_per_query": test_latency,
        "val_loss": val_loss,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
    }
    meta_text = json.dumps(_jsonable(meta), indent=2) + "\n"
    (run_dir / "meta.json").write_text(meta_text, encoding="utf-8")
    print(f"{run_name}: train_s={info['train_s']:.3f} val_loss={val_loss:.6g}")
    return run_dir


def run_all(cfg: TrainConfig, out_override: str | Path | None = None, force: bool = False) -> list[Path]:
    """Run every configured combination; returns the run directories written or skipped."""
    dataset_path = _dataset_path(cfg)
    out_root = Path(out_override) if out_override is not None else Path(cfg.out)
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root
    df = data.load_dataset(dataset_path)
    manifest = df.attrs.get("manifest") or {}
    commit, dirty = _git()
    written: list[Path] = []
    for task, model_name, spec, n_train, seed in product(
        cfg.tasks, cfg.models, cfg.splits, cfg.n_train, cfg.seeds
    ):
        run_dir = _run_one(
            df, manifest, commit, dirty, cfg, task, model_name, spec, n_train, seed, out_root, force
        )
        if run_dir is not None:
            written.append(run_dir)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("config", help="training YAML")
    parser.add_argument("--out", help="override the config's output directory")
    parser.add_argument("--force", action="store_true", help="replace existing run outputs")
    args = parser.parse_args(argv)
    cfg = TrainConfig.load(args.config)
    run_all(cfg, args.out, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
