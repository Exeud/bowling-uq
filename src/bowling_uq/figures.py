"""Report figures from evaluated training runs (WP5; requirements §6.2).

CLI::

    python -m bowling_uq.figures --results results --runs results/runs/mvp --out figures

``--results`` is the folder holding the CSVs written by :mod:`bowling_uq.evaluate`
(``design_A.csv``, ``summary_A.csv``, ``summary_B.csv``); ``--runs`` is the folder of run
directories (``meta.json`` + ``preds.npz``) used for the distributional figures.

"Pooled" means the test rows of seeds 0, 1, 2 of one (task, model, split, n_train) cell are
concatenated before plotting. Any figure whose required runs are missing is skipped with a
warning so the script works on a partially complete matrix.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import NullFormatter, NullLocator

from bowling_uq import metrics
from bowling_uq.data import NOMINAL_COLS, TASK_A_TARGETS
from bowling_uq.train import REPO_ROOT

MODELS_A = ["m0", "m2", "m3", "m5"]
MODELS_B = ["m0", "m2", "m5"]
SEEDS = (0, 1, 2)
DEG = 180.0 / np.pi

MODEL_COLOUR = {
    "m0": "tab:gray",
    "m2": "tab:blue",
    "m3": "tab:orange",
    "m5": "tab:green",
}
SPLIT_LABEL = {"iid": "IID", "ood_nom_v_ge_9": "OOD speed"}
TARGET_LABEL = {"entry_x": "entry x", "entry_angle": "entry angle"}
TARGET_UNIT = {"entry_x": "mm", "entry_angle": "deg"}
TARGET_SCALE = {"entry_x": 1000.0, "entry_angle": DEG}


def model_label(model: str) -> str:
    return model.upper()


def load_run(run_dir: Path) -> tuple[dict, dict[str, np.ndarray]]:
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    with np.load(run_dir / "preds.npz") as z:
        arrays = {k: z[k] for k in z.files}
    return meta, arrays


def pooled_arrays(
    runs_root: Path, task: str, model: str, split: str, n_train: str, seeds: tuple[int, ...] = SEEDS
) -> dict[str, np.ndarray] | None:
    """Concatenated test arrays for one cell; None if no run with preds exists."""
    parts = []
    for seed in seeds:
        run_dir = runs_root / f"{task}_{model}_{split}_n{n_train}_s{seed}"
        if (run_dir / "preds.npz").is_file():
            _, z = load_run(run_dir)
            parts.append({k: v for k, v in z.items() if k.startswith("test_")})
    if not parts:
        return None
    keys = parts[0].keys()
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}


def _save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


# ── Figure 1: strike reliability ─────────────────────────────────────────────


def fig_reliability_strike(runs_root: Path, out_dir: Path) -> None:
    data = {}
    for model in MODELS_B:
        z = pooled_arrays(runs_root, "B", model, "iid", "all")
        if z is None:
            continue
        y = z["test_y"].astype(np.int64)
        strike = (y == z["test_probs"].shape[1] - 1).astype(np.float64)
        data[model] = (z["test_probs"][:, -1], strike)
    if not data:
        warnings.warn("reliability_strike: no T-B iid n=all runs found, skipping", stacklevel=2)
        return
    base_rate = float(np.mean([s.mean() for _, s in data.values()]))

    fig, (ax_rel, ax_hist) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax_rel.plot([0, 1], [0, 1], "k--", lw=1, label="ideal")
    for model, (p, s) in data.items():
        count, mean_p, freq = metrics.reliability_bins(p, s, n_bins=10)
        nz = count > 0
        ax_rel.scatter(
            mean_p[nz],
            freq[nz],
            s=30 + 300 * count[nz] / count.sum(),
            color=MODEL_COLOUR[model],
            alpha=0.8,
            label=f"{model_label(model)} (ECE {metrics.binary_ece(p, s):.3f})",
        )
        for b in np.flatnonzero(nz):
            ax_rel.annotate(
                f"{int(count[b])}/{int(round(freq[b] * count[b]))}",
                (mean_p[b], freq[b]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7,
                color=MODEL_COLOUR[model],
            )
        ax_hist.hist(
            p,
            bins=20,
            range=(0, 1),
            histtype="step",
            color=MODEL_COLOUR[model],
            lw=1.5,
            label=model_label(model),
        )
    ax_rel.set_xlabel("mean predicted P(strike)")
    ax_rel.set_ylabel("observed strike frequency")
    ax_rel.set_xlim(0, 1)
    ax_rel.set_ylim(0, 1)
    ax_rel.legend(loc="upper left", fontsize=8)
    ax_hist.set_yscale("log")
    ax_hist.set_xlabel("predicted P(strike)")
    ax_hist.set_ylabel("count (log)")
    ax_hist.legend(fontsize=8)
    fig.suptitle(f"Task B strike calibration (IID, all data, seeds pooled; base rate {base_rate:.2%})")
    _save(fig, out_dir, "reliability_strike.png")


# ── Figure 2: central coverage curves ────────────────────────────────────────


def fig_coverage_curve(runs_root: Path, out_dir: Path) -> None:
    levels = np.round(np.arange(0.05, 0.951, 0.05), 2)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    drew = False
    for i, split in enumerate(("iid", "ood_nom_v_ge_9")):
        for j, target in enumerate(TASK_A_TARGETS):
            ax = axes[i, j]
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            for model in MODELS_A:
                z = pooled_arrays(runs_root, "A", model, split, "all")
                if z is None:
                    continue
                pit = metrics.mixture_cdf(z["test_mean"], z["test_var"], z["test_y"])
                cov = [metrics.central_coverage(pit, p)[TASK_A_TARGETS.index(target)] for p in levels]
                ax.plot(levels, cov, "-o", ms=3, color=MODEL_COLOUR[model], label=model_label(model))
                drew = True
            ax.set_title(f"{SPLIT_LABEL[split]} — {TARGET_LABEL[target]}")
            ax.grid(alpha=0.3)
    if not drew:
        plt.close(fig)
        warnings.warn("coverage_curve: no T-A n=all runs found, skipping", stacklevel=2)
        return
    for ax in axes[-1, :]:
        ax.set_xlabel("nominal central coverage")
    for ax in axes[:, 0]:
        ax.set_ylabel("empirical coverage")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Task A central coverage vs nominal level (all data, seeds pooled)")
    _save(fig, out_dir, "coverage_curve.png")


# ── Figure 3: PIT histograms ──────────────────────────────────────────────────


def fig_pit_hist(runs_root: Path, out_dir: Path) -> None:
    cols = [(split, target) for split in ("iid", "ood_nom_v_ge_9") for target in TASK_A_TARGETS]
    fig, axes = plt.subplots(len(MODELS_A), len(cols), figsize=(13, 10), sharex=True, sharey=True)
    drew = False
    for i, model in enumerate(MODELS_A):
        for j, (split, target) in enumerate(cols):
            ax = axes[i, j]
            ax.axhline(1.0, color="k", ls="--", lw=1)
            z = pooled_arrays(runs_root, "A", model, split, "all")
            if z is not None:
                pit = metrics.mixture_cdf(z["test_mean"], z["test_var"], z["test_y"])
                ax.hist(
                    pit[:, TASK_A_TARGETS.index(target)],
                    bins=20,
                    range=(0, 1),
                    density=True,
                    color=MODEL_COLOUR[model],
                    alpha=0.75,
                )
                drew = True
            if i == 0:
                ax.set_title(f"{TARGET_LABEL[target]}\n{SPLIT_LABEL[split]}", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{model_label(model)}\ndensity")
    if not drew:
        plt.close(fig)
        warnings.warn("pit_hist: no T-A n=all runs found, skipping", stacklevel=2)
        return
    fig.suptitle("Task A PIT histograms (all data, seeds pooled)")
    _save(fig, out_dir, "pit_hist.png")


# ── Figure 4: calibration map ─────────────────────────────────────────────────


def fig_calibration_map(results_dir: Path, out_dir: Path) -> None:
    path = results_dir / "design_A.csv"
    if not path.is_file():
        warnings.warn(f"calibration_map: {path} missing, skipping", stacklevel=2)
        return
    df = pd.read_csv(path)
    df = df[(df["split"] == "iid") & (df["n_train"] == "all") & df["model"].isin(["m2", "m3", "m5"])]
    if df.empty:
        warnings.warn("calibration_map: no iid n=all design rows for m2/m3/m5, skipping", stacklevel=2)
        return

    models = [m for m in ("m2", "m3", "m5") if m in set(df["model"])]
    fig, axes = plt.subplots(len(TASK_A_TARGETS), len(models), figsize=(4.5 * len(models), 8), squeeze=False)
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    drew = False
    for i, target in enumerate(TASK_A_TARGETS):
        for j, model in enumerate(models):
            ax = axes[i, j]
            sub = df[df["model"] == model].dropna(subset=[f"{target}_emp_std"])
            sub = sub[sub[f"{target}_emp_std"] > 0]
            if len(sub):
                ratio = np.log(sub[f"{target}_pred_std"] / sub[f"{target}_emp_std"]).clip(-1, 1)
                ax.scatter(
                    sub["nom_x0"], sub["nom_theta"] * DEG, c=ratio, cmap="RdBu_r", norm=norm, s=18, alpha=0.8
                )
                drew = True
            if i == 0:
                ax.set_title(model_label(model))
            if j == 0:
                ax.set_ylabel(f"{TARGET_LABEL[target]}\nnom_theta (deg)")
            ax.set_xlabel("nom_x0 (m)")
    if not drew:
        plt.close(fig)
        warnings.warn("calibration_map: no usable emp_std rows, skipping", stacklevel=2)
        return
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="RdBu_r"), ax=axes.ravel().tolist(), shrink=0.8)
    cbar.set_label("log(predicted σ / repeat σ)  (>0 under-confident, <0 over-confident)")
    fig.suptitle("Task A per-design calibration map (IID, all data, seeds pooled)")
    _save(fig, out_dir, "calibration_map.png")


# ── Figure 5: data efficiency ─────────────────────────────────────────────────


def _summary_curve(
    df: pd.DataFrame, task: str, model: str, split: str, metric: str, target: str | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    sub = df[(df["task"] == task) & (df["model"] == model) & (df["split"] == split)]
    if target is not None:
        if "target" not in df.columns:
            return None
        sub = sub[sub["target"] == target]
    sub = sub.dropna(subset=[f"{metric}_mean"]).sort_values("n_train_designs_mean")
    if sub.empty:
        return None
    return (
        sub["n_train_designs_mean"].to_numpy(),
        sub[f"{metric}_mean"].to_numpy(),
        sub[f"{metric}_std"].to_numpy(),
    )


def fig_data_efficiency(results_dir: Path, out_dir: Path) -> None:
    pa, pb = results_dir / "summary_A.csv", results_dir / "summary_B.csv"
    if not (pa.is_file() or pb.is_file()):
        warnings.warn("data_efficiency: no summary CSVs found, skipping", stacklevel=2)
        return
    sa = pd.read_csv(pa) if pa.is_file() else pd.DataFrame()
    sb = pd.read_csv(pb) if pb.is_file() else pd.DataFrame()

    panels = [
        ("A", "entry_x", "crps", f"CRPS {TARGET_LABEL['entry_x']} (mm)", 1000.0),
        ("A", "entry_angle", "crps", f"CRPS {TARGET_LABEL['entry_angle']} (deg)", DEG),
        ("B", None, "log_score", "log score", 1.0),
        ("B", None, "rps", "RPS", 1.0),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    drew = False
    for ax, (task, target, metric, title, scale) in zip(axes.ravel(), panels, strict=True):
        df = sa if task == "A" else sb
        if df.empty:
            continue
        for model in MODELS_A if task == "A" else MODELS_B:
            for split, ls in (("iid", "-"), ("ood_nom_v_ge_9", "--")):
                got = _summary_curve(df, task, model, split, metric, target)
                if got is None:
                    continue
                x, mean, std = got
                ax.errorbar(
                    x,
                    mean * scale,
                    yerr=std * scale,
                    ls=ls,
                    marker="o",
                    ms=3,
                    capsize=3,
                    color=MODEL_COLOUR[model],
                    label=f"{model_label(model)} {SPLIT_LABEL[split]}",
                )
                drew = True
        ax.set_xscale("log")
        groups = df.groupby("n_train")["n_train_designs_mean"].max().sort_values()
        ax.set_xticks(list(groups), [str(k) for k in groups.index])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("n train designs")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    if not drew:
        plt.close(fig)
        warnings.warn("data_efficiency: no data-efficiency rows found, skipping", stacklevel=2)
        return
    axes.ravel()[0].legend(fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.suptitle("Data efficiency (mean ± std over seeds)")
    _save(fig, out_dir, "data_efficiency.png")


# ── Figure 6: pinfall examples ────────────────────────────────────────────────


def fig_pinfall_examples(runs_root: Path, out_dir: Path) -> None:
    zs = {}
    for model in ("m2", "m5"):
        z = pooled_arrays(runs_root, "B", model, "iid", "all", seeds=(0,))
        if z is None:
            warnings.warn(f"pinfall_examples: B_{model}_iid_nall_s0 missing, skipping", stacklevel=2)
            return
        zs[model] = z

    ref = zs["m5"]
    probs, y, g, X = ref["test_probs"], ref["test_y"].astype(np.int64), ref["test_design_id"], ref["test_X"]
    n_cls = probs.shape[1]
    ids = np.unique(g)
    emp = np.stack([np.bincount(y[g == gid], minlength=n_cls) / (g == gid).sum() for gid in ids])
    emp_entropy = metrics.entropy(emp)
    kl5 = metrics.kl_empirical(probs, y, g)

    row1 = ids[np.argsort(emp_entropy)[::-1][:3]]
    kl_order = ids[np.argsort(kl5)[::-1]]
    row2 = [gid for gid in kl_order if gid not in set(row1)][:3]

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    classes = np.arange(n_cls)
    width = 0.28
    for col, gid in enumerate(list(row1) + list(row2)):
        ax = axes[col // 3, col % 3]
        i0 = int(np.flatnonzero(g == gid)[0])
        p2 = zs["m2"]["test_probs"][zs["m2"]["test_design_id"] == gid].mean(axis=0)
        p5 = probs[g == gid].mean(axis=0)
        ax.bar(classes - width, emp[ids == gid][0], width=width, color="tab:gray", label="repeats")
        ax.bar(classes, p2, width=width, color=MODEL_COLOUR["m2"], alpha=0.85, label="M2")
        ax.bar(classes + width, p5, width=width, color=MODEL_COLOUR["m5"], alpha=0.85, label="M5")
        nom = dict(zip(NOMINAL_COLS, X[i0], strict=True))
        ax.set_title(
            f"design {gid}: v={nom['nom_v']:.1f}, x0={nom['nom_x0']:.3f}, "
            f"θ={nom['nom_theta'] * DEG:.1f}°, ωz={nom['nom_omega_z']:.0f}",
            fontsize=8,
        )
        ax.set_xticks(classes)
        ax.set_ylim(0, 1)
        if col == 0:
            ax.legend(fontsize=7)
        ax.set_xlabel("pins down")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.suptitle(
        "Task B example pinfall distributions (IID, all data, seed 0)\n"
        "top: highest repeat entropy; bottom: largest M5 KL(emp‖pred)"
    )
    _save(fig, out_dir, "pinfall_examples.png")


# ── CLI ───────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", default="results", help="folder holding the evaluate CSVs")
    parser.add_argument("--runs", default="results/runs/mvp", help="folder of run directories")
    parser.add_argument("--out", default="figures", help="output folder for PNGs")
    args = parser.parse_args(argv)

    def resolve(p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else REPO_ROOT / q

    results_dir, runs_root, out_dir = resolve(args.results), resolve(args.runs), resolve(args.out)
    fig_reliability_strike(runs_root, out_dir)
    fig_coverage_curve(runs_root, out_dir)
    fig_pit_hist(runs_root, out_dir)
    fig_calibration_map(results_dir, out_dir)
    fig_data_efficiency(results_dir, out_dir)
    fig_pinfall_examples(runs_root, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
