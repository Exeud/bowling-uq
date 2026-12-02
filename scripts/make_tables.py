"""Build the results tables (markdown) from the evaluate summary CSVs.

Usage::

    python scripts/make_tables.py [--results results] [--readme README.md]

Reads ``summary_A.csv`` and ``summary_B.csv`` under ``--results`` and writes
``<results>/tables.md``. If ``--readme`` points at a file containing the markers
``<!-- tables:start -->`` and ``<!-- tables:end -->``, the text between them is replaced
with the same markdown; without the markers the README is left alone.

Cells are "mean ± std" over seeds (empty -> "—"). entry_x lengths are shown in mm,
entry_angle in degrees; NLL stays in SI units.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEG = 180.0 / math.pi

MODELS_A = ["m0", "m2", "m3", "m5"]
MODELS_B = ["m0", "m2", "m5"]
SPLITS = ["iid", "ood_nom_v_ge_9"]
SPLIT_LABEL = {"iid": "IID", "ood_nom_v_ge_9": "OOD speed"}
N_TRAINS = ["50", "200", "all"]
START, END = "<!-- tables:start -->", "<!-- tables:end -->"


def cell(
    row: pd.Series | None, metric: str, scale: float = 1.0, fmt: str = "{:.3f}", pct: bool = False
) -> str:
    """ "mean ± std" for one summary row, or "—" when missing."""
    if row is None:
        return "—"
    mean, std = row.get(f"{metric}_mean"), row.get(f"{metric}_std")
    if mean is None or not np.isfinite(mean):
        return "—"
    m = mean * (100.0 if pct else scale)
    if std is None or not np.isfinite(std):
        return fmt.format(m)
    s = std * (100.0 if pct else scale)
    return f"{fmt.format(m)} ± {fmt.format(s)}"


def get_row(df: pd.DataFrame, **kw) -> pd.Series | None:
    if df.empty or any(k not in df.columns for k in kw):
        return None
    mask = pd.Series(True, index=df.index)
    for k, v in kw.items():
        mask &= df[k].astype(str) == str(v)
    sub = df[mask]
    return sub.iloc[0] if len(sub) else None


def md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def t1(sa: pd.DataFrame) -> str:
    header = ["split", "model", "RMSE", "CRPS", "NLL", "90% cov", "PIT-ECE", "mean σ"]
    parts = []
    for target, scale, unit in (("entry_x", 1000.0, "mm"), ("entry_angle", DEG, "deg")):
        f = "{:.1f}" if target == "entry_x" else "{:.3f}"
        rows = []
        for split in SPLITS:
            for model in MODELS_A:
                r = get_row(sa, model=model, split=split, n_train="all", target=target)
                rows.append(
                    [
                        SPLIT_LABEL[split],
                        model.upper(),
                        cell(r, "rmse", scale, f),
                        cell(r, "crps", scale, f),
                        cell(r, "nll"),
                        cell(r, "cov90", pct=True, fmt="{:.1f}"),
                        cell(r, "pit_ece"),
                        cell(r, "mean_std", scale, f),
                    ]
                )
        title = f"### T1{'ab'[len(parts)]}: Task A {target} ({unit}), all training data"
        parts.append(title + "\n\n" + md_table(header, rows))
    note = "RMSE, CRPS and mean σ in mm / deg; NLL in SI units (m, rad); coverage in %."
    return "\n\n".join(parts) + "\n\n" + note


def t2(sa: pd.DataFrame) -> str:
    header = ["model"]
    for t in ("entry_x", "entry_angle"):
        header += [f"{t}: by M5 σ", f"{t}: by repeat σ (LOO)"]
    rows = []
    for model in MODELS_A:
        line = [model.upper()]
        for target in ("entry_x", "entry_angle"):
            r = get_row(sa, model=model, split="iid", n_train="all", target=target)
            for kind in ("m5sd", "noise"):
                vals = " / ".join(cell(r, f"cov90_{kind}_t{b}", pct=True, fmt="{:.0f}") for b in (1, 2, 3))
                line.append(vals)
        rows.append(line)
    return (
        "### T2: Task A, 90% coverage in low / mid / high noise terciles (IID, all data)\n\n"
        + md_table(header, rows)
        + "\n\nRows are binned by a noise-level key that is the same for every model: M5's predicted σ"
        " on the same test rows, or the std of the *other* repeats of the row's design point (leave-one-out,"
        " so the key is independent of the row's own residual; noisier, since it uses 9 repeats)."
    )


def t3(sb: pd.DataFrame) -> str:
    header = [
        "split",
        "model",
        "log score",
        "RPS",
        "mode acc %",
        "MAE (pins)",
        "entropy",
        "KL(emp‖pred)",
        "strike Brier",
        "strike ECE",
        "max P(strike)",
        "strike rate %",
    ]
    rows = []
    for split in SPLITS:
        for model in MODELS_B:
            r = get_row(sb, model=model, split=split, n_train="all")
            rows.append(
                [
                    SPLIT_LABEL[split],
                    model.upper(),
                    cell(r, "log_score"),
                    cell(r, "rps"),
                    cell(r, "mode_acc", pct=True, fmt="{:.1f}"),
                    cell(r, "mae_median"),
                    cell(r, "entropy"),
                    cell(r, "kl_emp"),
                    cell(r, "strike_brier"),
                    cell(r, "strike_ece"),
                    cell(r, "p_strike_max"),
                    cell(r, "strike_rate", pct=True, fmt="{:.1f}"),
                ]
            )
    return "### T3: Task B, all training data\n\n" + md_table(header, rows)


def t4(sa: pd.DataFrame, sb: pd.DataFrame) -> str:
    header = ["split", "model"]
    header += [f"CRPS entry_x (mm) n={n}" for n in N_TRAINS]
    header += [f"CRPS entry_angle (deg) n={n}" for n in N_TRAINS]
    header += [f"T-B log score n={n}" for n in N_TRAINS]
    rows = []
    for split in SPLITS:
        for model in MODELS_A:
            line = [SPLIT_LABEL[split], model.upper()]
            for target, scale in (("entry_x", 1000.0), ("entry_angle", DEG)):
                for n in N_TRAINS:
                    r = get_row(sa, model=model, split=split, n_train=n, target=target)
                    line.append(cell(r, "crps", scale, "{:.1f}" if target == "entry_x" else "{:.3f}"))
            for n in N_TRAINS:
                r = get_row(sb, model=model, split=split, n_train=n) if model in MODELS_B else None
                line.append(cell(r, "log_score"))
            rows.append(line)
    return "### T4: Data efficiency\n\n" + md_table(header, rows)


def t5(sa: pd.DataFrame, sb: pd.DataFrame) -> str:
    header = ["task", "model", "train s", "params", "predict µs/query"]
    rows = []
    for task, df, models in (("A", sa, MODELS_A), ("B", sb, MODELS_B)):
        for model in models:
            r = get_row(df, model=model, split="iid", n_train="all")
            rows.append(
                [
                    task,
                    model.upper(),
                    cell(r, "train_s", fmt="{:.0f}"),
                    cell(r, "n_params", fmt="{:.0f}"),
                    cell(r, "latency_us", fmt="{:.1f}"),
                ]
            )
    return "### T5: Cost (IID, all data)\n\n" + md_table(header, rows)


def _series(df: pd.DataFrame, col: str) -> pd.Series:
    """col indexed by model, or an empty Series when the column/rows are absent."""
    if df.empty or col not in df.columns or "model" not in df.columns:
        return pd.Series(dtype=float)
    return df.set_index("model")[col]


def _order(scores: dict[str, float]) -> str:
    """'M5 (1.23) > M3 (1.45) > ...' for lower-is-better scores; missing models dropped."""
    if not scores:
        return "—"
    items = sorted(scores.items(), key=lambda kv: kv[1])
    return " > ".join(f"{m.upper()} ({v:.3g})" for m, v in items)


def _matches(observed: dict[str, float], expected: str) -> str:
    """Check observed scores against e.g. 'M3 ≥ M5 > M2 > M0' (lower is better).

    ``≥`` joins models into a tie group whose internal order is free; every model in a group must
    score strictly better (lower) than every model in the next group.
    """
    groups = [[m.strip().lower() for m in g.split("≥")] for g in expected.split(">")]
    if any(m not in observed for g in groups for m in g):
        return "—"
    for better, worse in zip(groups, groups[1:], strict=False):
        if not max(observed[m] for m in better) < min(observed[m] for m in worse):
            return "no"
    return "yes"


def _seed_scores(ma: pd.DataFrame, mb: pd.DataFrame, task: str, split: str, n: str) -> pd.DataFrame:
    """Main score per (seed, model): task A sums NLL over the two targets, task B uses log score."""
    df = ma if task == "A" else mb
    if df.empty:
        return pd.DataFrame()
    sub = df[(df["split"] == split) & (df["n_train"].astype(str) == n)]
    col = "nll" if task == "A" else "log_score"
    return sub.groupby(["seed", "model"])[col].sum().unstack("model")


def _pairs(per_seed: pd.DataFrame, expected: str) -> str:
    """For consecutive groups in the expected order: seeds where the better model wins, and Δ."""
    groups = [[m.strip().lower() for m in g.split("≥")] for g in expected.split(">")]
    out = []
    for better, worse in zip(groups, groups[1:], strict=False):
        for a in better:
            for b in worse:
                if a not in per_seed or b not in per_seed:
                    continue
                d = (per_seed[a] - per_seed[b]).dropna()
                won = f"{int((d < 0).sum())}/{len(d)}"
                out.append(f"{a.upper()}<{b.upper()} {won}, Δ {d.mean():+.3f} ± {d.std(ddof=1):.3f}")
    return "; ".join(out) or "—"


def t6(sa: pd.DataFrame, sb: pd.DataFrame, ma: pd.DataFrame, mb: pd.DataFrame) -> str:
    specs = [
        ("A", "iid", "all", "M5 > M3 > M2 > M0"),
        ("A", "iid", "50", "M3 > M5 > M2 > M0"),
        ("A", "ood_nom_v_ge_9", "all", "M3 ≥ M5 > M2 > M0"),
        ("B", "iid", "all", "M5 > M2 > M0"),
    ]
    header = ["cell", "expected", "observed (main score)", "matches", "expected pairs: seeds won, paired Δ"]
    rows = []
    for task, split, n, expected in specs:
        per_seed = _seed_scores(ma, mb, task, split, n)
        means = per_seed.mean().to_dict() if len(per_seed) else {}
        rows.append(
            [
                f"(T-{task}, {SPLIT_LABEL[split]}, n={n})",
                expected,
                _order(means),
                _matches(means, expected),
                _pairs(per_seed, expected),
            ]
        )
    return (
        "### T6: Pre-registered rankings\n\n"
        + md_table(header, rows)
        + "\n\nMain score (lower is better): T-A, the NLL of entry_x plus the NLL of entry_angle (SI units);"
        " T-B, the log score. Δ is the per-seed difference (better − worse model on the same split),"
        " mean ± std over the 3 seeds. CRPS per target is in T1."
    )


def build_markdown(results_dir: Path) -> str:
    sa = (
        pd.read_csv(results_dir / "summary_A.csv")
        if (results_dir / "summary_A.csv").is_file()
        else pd.DataFrame(columns=["task", "model", "split", "n_train", "target"])
    )
    sb = (
        pd.read_csv(results_dir / "summary_B.csv")
        if (results_dir / "summary_B.csv").is_file()
        else pd.DataFrame(columns=["task", "model", "split", "n_train"])
    )
    for df in (sa, sb):
        if "task" not in df.columns:
            df["task"] = "A" if df is sa else "B"
    ma = (
        pd.read_csv(results_dir / "metrics_A.csv")
        if (results_dir / "metrics_A.csv").is_file()
        else pd.DataFrame()
    )
    mb = (
        pd.read_csv(results_dir / "metrics_B.csv")
        if (results_dir / "metrics_B.csv").is_file()
        else pd.DataFrame()
    )
    return "\n\n".join([t1(sa), t2(sa), t3(sb), t4(sa, sb), t5(sa, sb), t6(sa, sb, ma, mb)]) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", default="results", help="folder with summary_*.csv")
    parser.add_argument("--readme", default="README.md", help="README to update between markers")
    args = parser.parse_args(argv)

    results_dir = Path(args.results)
    if not results_dir.is_absolute():
        results_dir = REPO_ROOT / results_dir
    readme = Path(args.readme)
    if not readme.is_absolute():
        readme = REPO_ROOT / readme

    md = build_markdown(results_dir)
    out = results_dir / "tables.md"
    out.write_text(md, encoding="utf-8")
    print(f"wrote {out}")

    if readme.is_file():
        text = readme.read_text(encoding="utf-8")
        if START in text and END in text:
            pre, rest = text.split(START, 1)
            _, post = rest.split(END, 1)
            readme.write_text(f"{pre}{START}\n\n{md}\n{END}{post}", encoding="utf-8")
            print(f"updated {readme}")
        else:
            print(f"{readme}: no tables markers, left unchanged")
    else:
        print(f"{readme}: not found, skipped", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
