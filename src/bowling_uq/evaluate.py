"""Evaluate every training run's test predictions (WP5.2; requirements §6.2).

Reads ``<runs>/<name>/<run>/{meta.json, preds.npz}`` written by :mod:`bowling_uq.train` and writes:

* ``metrics_A.csv``: one row per task-A run and target (``entry_x``, ``entry_angle``);
* ``metrics_B.csv``: one row per task-B run;
* ``design_A.csv`` / ``design_B.csv``: one row per run and test design point (for maps);
* ``summary_A.csv`` / ``summary_B.csv``: mean and std over seeds.

Every metric row carries the run's config, seed, training commit and dataset hash, plus the commit
the evaluation ran at. All values are in SI units (m, rad); tables and figures convert to degrees.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bowling_uq import metrics
from bowling_uq.data import NOMINAL_COLS, TASK_A_TARGETS
from bowling_uq.train import REPO_ROOT, _git

KEYS = ["task", "model", "split", "n_train", "seed"]
PART = "test"


def load_run(run_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    with np.load(run_dir / "preds.npz") as z:
        arrays = {k: z[k] for k in z.files}
    return meta, arrays


def run_info(meta: dict[str, Any], run_dir: Path, eval_commit: str | None) -> dict[str, Any]:
    fit = meta.get("fit", {})
    return {
        "run": run_dir.name,
        "task": meta["task"],
        "model": meta["model"],
        "split": meta["split_name"],
        "n_train": "all" if meta["n_train"] is None else str(meta["n_train"]),
        "seed": meta["seed"],
        "n_train_designs": meta["parts"]["train"]["design_ids"],
        "n_test_designs": meta["parts"][PART]["design_ids"],
        "n_test_rows": meta["parts"][PART]["rows"],
        "train_s": fit.get("train_s"),
        "n_params": fit.get("n_params"),
        "latency_us": meta.get("predict_latency_us_per_query"),
        "dataset_id": meta["dataset"]["dataset_id"],
        "outputs_sha256": meta["dataset"]["outputs_sha256"],
        "train_commit": meta["bowling_uq_commit"],
        "train_dirty": meta["bowling_uq_dirty"],
        "eval_commit": eval_commit,
    }


def _per_design(design_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ids, first = np.unique(design_id, return_index=True)
    return ids, first


def evaluate_a(
    info: dict[str, Any], z: dict[str, np.ndarray], ref: dict[str, np.ndarray] | None = None
) -> tuple[list[dict], list[dict]]:
    """Task-A rows. ``ref`` is the matching M5 run (same split, size and seed, so the same test
    rows): its predicted σ is a smooth noise-level key for binning every model's coverage."""
    mean, var, y, g, X = (z[f"{PART}_{k}"] for k in ("mean", "var", "y", "design_id", "X"))
    m = metrics.regression_metrics(mean, var, y)
    pit = metrics.mixture_cdf(mean, var, y)
    _, total_var = metrics.mixture_moments(mean, var)
    pred_std = np.sqrt(total_var)
    noise_std = metrics.design_std(y, g)
    loo_std = metrics.loo_design_std(y, g)
    ok = np.isfinite(loo_std).all(axis=1)
    by_pred = metrics.binned_coverage(pit, pred_std)
    by_noise = metrics.binned_coverage(pit[ok], loo_std[ok])
    by_ref = np.full_like(by_pred, np.nan)
    if ref is not None:
        if not np.array_equal(ref[f"{PART}_run_id"], z[f"{PART}_run_id"]):
            raise ValueError(f"{info['run']}: M5 reference run has different test rows")
        by_ref = metrics.binned_coverage(
            pit, np.sqrt(metrics.mixture_moments(ref[f"{PART}_mean"], ref[f"{PART}_var"])[1])
        )
    rows = []
    for j, target in enumerate(TASK_A_TARGETS):
        row = {**info, "target": target, **{k: float(v[j]) for k, v in m.items()}}
        for b in range(3):
            row[f"cov90_pred_t{b + 1}"] = float(by_pred[b, j])
            row[f"cov90_noise_t{b + 1}"] = float(by_noise[b, j])
            row[f"cov90_m5sd_t{b + 1}"] = float(by_ref[b, j])
        row["pred_std_distinct"] = int(len(np.unique(np.round(pred_std[:, j], 12))))
        rows.append(row)

    ids, first = _per_design(g)
    inside = np.abs(pit - 0.5) <= 0.45
    design_rows = []
    for gid, i0 in zip(ids, first, strict=True):
        idx = g == gid
        rec = {k: info[k] for k in ("run", *KEYS)}
        rec["design_id"] = int(gid)
        rec.update({c: float(X[i0, c_i]) for c_i, c in enumerate(NOMINAL_COLS)})
        rec["n_rows"] = int(idx.sum())
        for j, target in enumerate(TASK_A_TARGETS):
            rec[f"{target}_cov90"] = float(inside[idx, j].mean())
            rec[f"{target}_pit_mean"] = float(pit[idx, j].mean())
            rec[f"{target}_pred_std"] = float(pred_std[i0, j])
            rec[f"{target}_emp_std"] = float(noise_std[i0, j])
            rec[f"{target}_abs_err"] = float(np.abs(mean[idx, :, j].mean(axis=1) - y[idx, j]).mean())
        design_rows.append(rec)
    return rows, design_rows


def evaluate_b(info: dict[str, Any], z: dict[str, np.ndarray]) -> tuple[list[dict], list[dict]]:
    probs, y, g, X = (z[f"{PART}_{k}"] for k in ("probs", "y", "design_id", "X"))
    y = y.astype(np.int64)
    row = {**info, **metrics.categorical_metrics(probs, y, g)}
    ids, first = _per_design(g)
    kl = metrics.kl_empirical(probs, y, g)
    classes = np.arange(probs.shape[1])
    design_rows = []
    for gid, i0, kl_g in zip(ids, first, kl, strict=True):
        idx = g == gid
        q = probs[idx].mean(axis=0)
        rec = {k: info[k] for k in ("run", *KEYS)}
        rec["design_id"] = int(gid)
        rec.update({c: float(X[i0, c_i]) for c_i, c in enumerate(NOMINAL_COLS)})
        rec["n_rows"] = int(idx.sum())
        rec["kl_emp"] = float(kl_g)
        rec["log_score"] = float(metrics.log_score(probs[idx], y[idx]).mean())
        rec["pred_mean_pins"] = float((q * classes).sum())
        rec["emp_mean_pins"] = float(y[idx].mean())
        rec["pred_p_strike"] = float(q[-1])
        rec["emp_strike"] = float((y[idx] == classes[-1]).mean())
        rec["emp_gutter_or_zero"] = float((y[idx] == 0).mean())
        design_rows.append(rec)
    return [row], design_rows


def summarise(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    skip = set(KEYS) | {"run", "target", "dataset_id", "outputs_sha256", "train_commit", "train_dirty"}
    skip |= {"eval_commit", "pred_std_distinct", "seed"}
    cols = [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]
    g = df.groupby(by, sort=False)[cols]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std"))
    out.insert(0, "n_seeds", df.groupby(by, sort=False).size())
    return out.reset_index()


def evaluate_all(runs_root: Path, out_dir: Path) -> dict[str, pd.DataFrame]:
    commit, dirty = _git()
    eval_commit = f"{commit}{'+dirty' if dirty else ''}" if commit else None
    rows: dict[str, list[dict]] = {"A": [], "B": [], "dA": [], "dB": []}
    run_dirs = sorted(p.parent for p in runs_root.glob("*/meta.json"))
    if not run_dirs:
        raise FileNotFoundError(f"no runs under {runs_root}")
    for run_dir in run_dirs:
        meta, z = load_run(run_dir)
        info = run_info(meta, run_dir, eval_commit)
        if meta["task"] == "A":
            ref_dir = run_dir.parent / run_dir.name.replace(f"A_{meta['model']}_", "A_m5_", 1)
            ref = load_run(ref_dir)[1] if (ref_dir / "preds.npz").is_file() else None
            r, d = evaluate_a(info, z, ref)
        else:
            r, d = evaluate_b(info, z)
        rows[meta["task"]] += r
        rows[f"d{meta['task']}"] += d
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = {}
    for key, name in (("A", "metrics_A"), ("B", "metrics_B"), ("dA", "design_A"), ("dB", "design_B")):
        if rows[key]:
            frames[name] = pd.DataFrame(rows[key])
            frames[name].to_csv(out_dir / f"{name}.csv", index=False, float_format="%.6g")
    group = ["task", "model", "split", "n_train"]
    if "metrics_A" in frames:
        frames["summary_A"] = summarise(frames["metrics_A"], [*group, "target"])
    if "metrics_B" in frames:
        frames["summary_B"] = summarise(frames["metrics_B"], group)
    for name in ("summary_A", "summary_B"):
        if name in frames:
            frames[name].to_csv(out_dir / f"{name}.csv", index=False, float_format="%.6g")
    print(f"evaluated {len(run_dirs)} runs -> {out_dir}")
    return frames


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", default="results/runs/mvp", help="folder of run directories")
    parser.add_argument("--out", default="results", help="output folder for the CSVs")
    args = parser.parse_args(argv)
    runs, out = Path(args.runs), Path(args.out)
    evaluate_all(
        runs if runs.is_absolute() else REPO_ROOT / runs, out if out.is_absolute() else REPO_ROOT / out
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
