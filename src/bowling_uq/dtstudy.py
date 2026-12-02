"""Δt convergence study (WP2.1, technical plan §5.2; assessment F15, F18).

Two dataset series, each the *same* ``inputs.jsonl`` run at several Δt (only ``dt`` differs in
``sim_settings.json``):

* ``dt_study_<dt>``: no noise, one repeat. Each run is compared with the same run at the
  reference Δt (plan §5.2 metrics), split by hook strength (nominal ω_z bins), because landing
  quantization gives a spin-dependent error floor (F18).
* ``dt_spread_<dt>``: release noise, repeats per design point. The within-point spread of the
  entry outcomes at each Δt is compared with the spread at the reference Δt: a ratio above 1
  means time discretisation is *adding* aleatoric noise that an emulator would learn.

Also reported per Δt: the residual of the entry angle against the closed-form prior
(``physics_prior.predict`` on the realised release), which is smooth in the inputs.

Decision rule (plan §5.2, pinfall criterion revised in WP2.1): the largest Δt whose
95th-percentile entry errors against the reference are below the release noise σ (σ_x0 = 0.01 m,
σ_θ = 0.2°) and whose pinfall *distribution* matches the reference as closely as a finer Δt does.
The plan's original per-run criterion (pins_down agreement ≥ 90%) is still reported, but it cannot
be met: pinfall is chaotic, and per-run agreement stays near 60% even between the reference and
half the reference step. The distributional criterion uses the ``dt_spread`` repeats: per design
point, the mean pins_down over the repeats and the RMS of its difference from the reference
(``pins_mean_rmsd``), plus the total-variation distance of the pooled pins_down histogram
(``pins_tv``). The Δt finer than the reference sets the floor for both.

Usage::

    python -m bowling_uq.dtstudy [--data data] [--ref 0.0025] [--out results] [--fig figures]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from bowling_uq.data import load_dataset
from bowling_uq.design import DEFAULT_NOISE_PARAMS
from bowling_uq.physics_prior import RADIUS, predict
from bowling_uq.schema import RELEASE_KEYS

DTS = (0.02, 0.01, 0.005, 0.0025, 0.00125)
REF_DT = 0.0025
HOOK_BINS = ((0.0, 10.0, "weak"), (10.0, 20.0, "medium"), (20.0, math.inf, "strong"))
SIGMA_X = DEFAULT_NOISE_PARAMS["release_sigma"]["x0"]
SIGMA_THETA = DEFAULT_NOISE_PARAMS["release_sigma"]["theta"]
MIN_AGREE = 0.90


def load_series(root: Path, prefix: str, dts=DTS) -> dict[float, pd.DataFrame]:
    """``{dt: df}`` for every ``<root>/<prefix>_<dt>`` folder that has outputs; checks the inputs match."""
    series = {}
    for dt in dts:
        path = root / f"{prefix}_{dt:g}"
        if not (path / "outputs.jsonl").exists():
            continue
        df = load_dataset(path)
        if not math.isclose(df.attrs["settings"]["dt"], dt, rel_tol=1e-6):
            raise ValueError(f"{path}: sim_settings dt {df.attrs['settings']['dt']} != {dt}")
        series[dt] = df.set_index("run_id", drop=False)
    if not series:
        raise FileNotFoundError(f"no {prefix}_<dt> datasets with outputs under {root}")
    first = next(iter(series.values()))
    for dt, df in series.items():
        if not first[list(RELEASE_KEYS)].equals(df[list(RELEASE_KEYS)]):
            raise ValueError(f"{prefix}_{dt:g}: inputs differ from the first dataset of the series")
    return series


def hook_bin(omega_z: pd.Series) -> pd.Series:
    out = pd.Series("", index=omega_z.index, dtype=object)
    for lo, hi, name in HOOK_BINS:
        out[(omega_z >= lo) & (omega_z < hi)] = name
    return out


def prior_angle_residual(df: pd.DataFrame) -> pd.Series:
    """entry_angle − prior entry angle (realised release); NaN where either misses the plane."""
    res = []
    for r in df.itertuples():
        p = predict(r.v, r.x0, r.h0, r.theta, r.omega_z)
        ok = p.entry_angle is not None and not pd.isna(r.entry_angle)
        res.append(r.entry_angle - p.entry_angle if ok else np.nan)
    return pd.Series(res, index=df.index)


def _q(x: pd.Series, q: float) -> float:
    x = x.dropna()
    return float(np.quantile(x, q)) if len(x) else np.nan


def compare(df: pd.DataFrame, ref: pd.DataFrame, dt: float) -> dict[str, float]:
    """Plan §5.2 metrics of one Δt against the reference, over the rows of ``df``."""
    ref = ref.loc[df.index]
    both = df["entry_x"].notna() & ref["entry_x"].notna()
    dx = (df["entry_x"] - ref["entry_x"]).abs()[both]
    da = np.degrees((df["entry_angle"] - ref["entry_angle"]).abs()[both])
    hamming = [bin(int(a) ^ int(b)).count("1") for a, b in zip(df["pin_mask"], ref["pin_mask"], strict=True)]
    skid_both = df["skid_end_z"].notna() & ref["skid_end_z"].notna()
    return {
        "n": len(df),
        "n_entry_both": int(both.sum()),
        "entry_status_disagree": int((df["entry_x"].notna() != ref["entry_x"].notna()).sum()),
        "entry_x_med_mm": 1e3 * _q(dx, 0.5),
        "entry_x_p95_mm": 1e3 * _q(dx, 0.95),
        "entry_angle_med_deg": _q(da, 0.5),
        "entry_angle_p95_deg": _q(da, 0.95),
        "landing_z_med_mm": 1e3 * _q((df["landing_z"] - ref["landing_z"]).abs(), 0.5),
        "landing_z_p95_mm": 1e3 * _q((df["landing_z"] - ref["landing_z"]).abs(), 0.95),
        "skid_end_z_med_mm": 1e3 * _q((df["skid_end_z"] - ref["skid_end_z"]).abs()[skid_both], 0.5),
        "skid_end_z_p95_mm": 1e3 * _q((df["skid_end_z"] - ref["skid_end_z"]).abs()[skid_both], 0.95),
        "skid_status_disagree": int((df["skid_end_z"].notna() != ref["skid_end_z"].notna()).sum()),
        "pins_agree": float((df["pins_down"] == ref["pins_down"]).mean()),
        "strike_agree": float((df["strike"] == ref["strike"]).mean()),
        "pin_mask_hamming_mean": float(np.mean(hamming)),
        "travel_per_step_r_max": float((df["v"] * dt / RADIUS).max()),
        "hop_max_med_mm": 1e3 * _q(df["hop_max"], 0.5),
        "prior_angle_rms_deg": float(np.degrees(np.sqrt(np.nanmean(df["prior_res"] ** 2)))),
        "gutter_rate": float(df["gutter"].mean()),
        "strike_rate": float(df["strike"].mean()),
        "ms_per_trial": float(df["wall_ms"].mean()),
    }


def convergence_table(series: dict[float, pd.DataFrame], ref_dt: float = REF_DT) -> pd.DataFrame:
    """One row per (Δt, hook bin), including bin ``all``."""
    ref = series[ref_dt]
    rows = []
    for dt, df in series.items():
        if dt == ref_dt:
            continue
        df = df.assign(prior_res=prior_angle_residual(df), hook=hook_bin(df["nom_omega_z"]))
        for name in ["all"] + [b[2] for b in HOOK_BINS]:
            part = df if name == "all" else df[df["hook"] == name]
            if len(part):
                rows.append({"dt": dt, "hook": name, **compare(part, ref, dt)})
    return pd.DataFrame(rows)


def spread_table(
    series: dict[float, pd.DataFrame], ref_dt: float = REF_DT, min_entry: int = 4
) -> pd.DataFrame:
    """Within-design spread of entry_x / entry_angle per Δt, and its ratio to the reference spread.

    Only design points where at least ``min_entry`` repeats reach the head-pin plane at both Δt.
    """

    def per_design(df: pd.DataFrame) -> pd.DataFrame:
        g = df.groupby("design_id")
        return pd.DataFrame(
            {
                "n_entry": g["entry_x"].count(),
                "sx": g["entry_x"].std(ddof=1),
                "sa": g["entry_angle"].std(ddof=1),
                "omega": g["nom_omega_z"].first(),
            }
        )

    ref = per_design(series[ref_dt])
    rows = []
    for dt, df in series.items():
        cur = per_design(df)
        ok = (cur["n_entry"] >= min_entry) & (ref["n_entry"] >= min_entry)
        cur, r = cur[ok], ref[ok]
        cur = cur.assign(hook=hook_bin(cur["omega"]))
        prior_res = prior_angle_residual(df)
        for name in ["all"] + [b[2] for b in HOOK_BINS]:
            sel = cur.index if name == "all" else cur.index[cur["hook"] == name]
            if not len(sel):
                continue
            rows_sel = df["design_id"].isin(sel)
            rows.append(
                {
                    "dt": dt,
                    "hook": name,
                    "n_design": len(sel),
                    "entry_x_std_med_mm": 1e3 * float(cur.loc[sel, "sx"].median()),
                    "entry_angle_std_med_deg": math.degrees(float(cur.loc[sel, "sa"].median())),
                    "angle_std_ratio_med": float((cur.loc[sel, "sa"] / r.loc[sel, "sa"]).median()),
                    "angle_std_ratio_max": float((cur.loc[sel, "sa"] / r.loc[sel, "sa"]).max()),
                    "x_std_ratio_med": float((cur.loc[sel, "sx"] / r.loc[sel, "sx"]).median()),
                    "prior_angle_rms_deg": float(np.degrees(np.sqrt(np.nanmean(prior_res[rows_sel] ** 2)))),
                }
            )
    return pd.DataFrame(rows)


def pinfall_table(series: dict[float, pd.DataFrame], ref_dt: float = REF_DT) -> pd.DataFrame:
    """Distributional pinfall agreement with the reference (repeats per design point)."""
    ref = series[ref_dt]
    ref_mean = ref.groupby("design_id")["pins_down"].mean()
    ref_strike = ref.groupby("design_id")["strike"].mean()
    ref_hist = np.bincount(ref["pins_down"], minlength=11) / len(ref)
    rows = []
    for dt, df in series.items():
        g = df.groupby("design_id")
        hist = np.bincount(df["pins_down"], minlength=11) / len(df)
        rows.append(
            {
                "dt": dt,
                "pins_mean": float(df["pins_down"].mean()),
                "strike_rate": float(df["strike"].mean()),
                "gutter_rate": float(df["gutter"].mean()),
                "pins_mean_rmsd": float(np.sqrt(((g["pins_down"].mean() - ref_mean) ** 2).mean())),
                "p_strike_rmsd": float(np.sqrt(((g["strike"].mean() - ref_strike) ** 2).mean())),
                "pins_tv": float(0.5 * np.abs(hist - ref_hist).sum()),
                "pins_agree_per_run": float((df["pins_down"] == ref.loc[df.index, "pins_down"]).mean()),
            }
        )
    return pd.DataFrame(rows)


def choose_dt(
    conv: pd.DataFrame, pinfall: pd.DataFrame, ref_dt: float = REF_DT
) -> tuple[float | None, pd.DataFrame]:
    """The rule in the module docstring, on the ``all`` rows (Δt coarser than the reference)."""
    finer = pinfall[pinfall["dt"] < ref_dt]
    if finer.empty:
        raise ValueError("the pinfall criterion needs a dt_spread run finer than the reference")
    floor = finer.sort_values("dt").iloc[-1]
    a = conv[(conv["hook"] == "all") & (conv["dt"] > ref_dt)]
    a = a.merge(pinfall[["dt", "pins_mean_rmsd", "pins_tv"]], on="dt", how="left")
    a["pass_x"] = a["entry_x_p95_mm"] < 1e3 * SIGMA_X
    a["pass_angle"] = a["entry_angle_p95_deg"] < math.degrees(SIGMA_THETA)
    a["pass_pins_per_run"] = a["pins_agree"] >= MIN_AGREE
    a["pass_pins_dist"] = (a["pins_mean_rmsd"] <= floor["pins_mean_rmsd"]) & (
        a["pins_tv"] <= floor["pins_tv"]
    )
    a["pass"] = a["pass_x"] & a["pass_angle"] & a["pass_pins_dist"]
    passing = a.loc[a["pass"], "dt"]
    rule = a[["dt", "pass_x", "pass_angle", "pass_pins_per_run", "pass_pins_dist", "pass"]]
    return (float(passing.max()) if len(passing) else None), rule


def plot(conv: pd.DataFrame, spread: pd.DataFrame, pinfall: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    styles = {"all": "k-o", "weak": "C0--s", "medium": "C1--^", "strong": "C3--v"}
    for hook, st in styles.items():
        c = conv[conv["hook"] == hook].sort_values("dt")
        axes[0].loglog(c["dt"], c["entry_angle_p95_deg"], st, label=hook)
        axes[1].semilogx(c["dt"], 100 * c["pins_agree"], st, label=hook)
    axes[0].axhline(math.degrees(SIGMA_THETA), color="grey", ls=":", label="σ_θ")
    axes[0].set(xlabel="Δt (s)", ylabel="|Δ entry angle| p95 (deg)", title="Entry angle vs reference")
    axes[1].axhline(100 * MIN_AGREE, color="grey", ls=":")
    axes[1].set(xlabel="Δt (s)", ylabel="pins_down agreement (%)", title="Pinfall per run vs reference")
    c = conv[conv["hook"] == "all"].sort_values("dt")
    axes[2].loglog(c["dt"], c["ms_per_trial"], "k-o", label="ms / trial")
    ax2 = axes[2].twinx()
    for hook, st in styles.items():
        s = spread[spread["hook"] == hook].sort_values("dt")
        ax2.semilogx(s["dt"], s["angle_std_ratio_max"], st.replace("--", ":").replace("-", ":"), alpha=0.7)
    ax2.set_ylabel("entry-angle spread / reference spread (max over points)")
    axes[2].set(xlabel="Δt (s)", ylabel="ms per trial", title="Cost (and spread inflation)")
    p = pinfall[pinfall["dt"] != REF_DT].sort_values("dt")
    axes[3].semilogx(p["dt"], p["pins_mean_rmsd"], "k-o", label="design-mean pins_down RMSD")
    axes[3].semilogx(p["dt"], 10 * p["pins_tv"], "C2-s", label="10 × histogram TV")
    axes[3].set(xlabel="Δt (s)", ylabel="distance to reference", title="Pinfall distribution vs reference")
    for ax in axes:
        ax.set_xticks(DTS, labels=[f"{d:g}" for d in DTS], minor=False)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    for ax in (axes[0], axes[1], axes[3]):
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _md(df: pd.DataFrame, cols: list[str], digits: int = 3) -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = "".join(
        "| " + " | ".join(f"{v:.{digits}g}" if isinstance(v, float) else str(v) for v in r) + " |\n"
        for r in df[cols].itertuples(index=False)
    )
    return head + body


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default="data")
    parser.add_argument("--ref", type=float, default=REF_DT)
    parser.add_argument("--out", default="results")
    parser.add_argument("--fig", default="figures")
    args = parser.parse_args(argv)
    root, out = Path(args.data), Path(args.out)

    conv = convergence_table(load_series(root, "dt_study"), args.ref)
    spread_series = load_series(root, "dt_spread")
    spread = spread_table(spread_series, args.ref)
    pinfall = pinfall_table(spread_series, args.ref)
    chosen, rule = choose_dt(conv, pinfall, args.ref)

    out.mkdir(parents=True, exist_ok=True)
    conv.to_csv(out / "dt_study.csv", index=False)
    spread.to_csv(out / "dt_spread.csv", index=False)
    pinfall.to_csv(out / "dt_pinfall.csv", index=False)
    plot(conv, spread, pinfall, Path(args.fig) / "dt_study.png")

    cols = [
        "dt",
        "hook",
        "n",
        "entry_status_disagree",
        "entry_x_med_mm",
        "entry_x_p95_mm",
        "entry_angle_med_deg",
        "entry_angle_p95_deg",
        "landing_z_p95_mm",
        "skid_end_z_p95_mm",
        "pins_agree",
        "pin_mask_hamming_mean",
        "travel_per_step_r_max",
        "prior_angle_rms_deg",
        "ms_per_trial",
    ]
    text = f"# Δt study (reference {args.ref:g} s)\n\n" + _md(conv, cols)
    text += "\n" + _md(pinfall, list(pinfall.columns))
    text += "\n" + _md(rule, list(rule.columns))
    text += "\n" + _md(spread, list(spread.columns))
    text += f"\nChosen Δt (plan §5.2 rule): {chosen}\n"
    (out / "dt_study.md").write_text(text, encoding="utf-8")
    print(text.encode("ascii", "replace").decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
