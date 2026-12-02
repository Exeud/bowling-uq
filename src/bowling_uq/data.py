"""Loading, aggregation, splits and normalisation (technical plan §3.1, requirements §4, §6.1).

One flat table per dataset: a row per run, with the realised release (``v, x0, h0, theta,
omega_z``), the nominal design point (``nom_*``), perturbation summaries and every output field.

Splits are always **by design point**: all repeats of a design point land in the same split, so
the k repeats can serve as the ground-truth outcome distribution for that point.

Tasks:
    * T-A (trajectory): ``(entry_x, entry_angle)``, only for runs that reach the head-pin plane;
    * T-B (pinfall): ``pins_down`` in 0..10 (and ``strike``), for every run.

Emulator inputs default to the **nominal** release: the emulator is asked for the outcome
distribution under the dataset's noise model, which is what the repeats sample.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bowling_uq.schema import N_PINS, RELEASE_KEYS, RunInput, RunOutput, SchemaError, read_jsonl
from bowling_uq.seeding import rng_for

NOMINAL_COLS = [f"nom_{k}" for k in RELEASE_KEYS]
REALISED_COLS = list(RELEASE_KEYS)
TASK_A_TARGETS = ["entry_x", "entry_angle"]
N_CLASSES = N_PINS + 1


# ── Loading ──────────────────────────────────────────────────────────────────


def load_dataset(path: str | Path, allow_errors: bool = False) -> pd.DataFrame:
    """Joins ``inputs.jsonl`` and ``outputs.jsonl`` on ``run_id`` (strict schema, 1:1).

    ``df.attrs`` holds ``settings``, ``manifest`` and ``design`` (parsed JSON, if present).
    """
    path = Path(path)
    inputs = read_jsonl(path / "inputs.jsonl", RunInput)
    outputs = read_jsonl(path / "outputs.jsonl", RunOutput)
    by_id = {o.run_id: o for o in outputs}
    if len(by_id) != len(outputs):
        raise SchemaError(f"{path}: duplicate run_id in outputs")
    in_ids = [r.run_id for r in inputs]
    if len(set(in_ids)) != len(in_ids):
        raise SchemaError(f"{path}: duplicate run_id in inputs")
    if set(in_ids) != set(by_id):
        missing, extra = sorted(set(in_ids) - set(by_id)), sorted(set(by_id) - set(in_ids))
        raise SchemaError(f"{path}: inputs/outputs differ (missing outputs {missing[:5]}, extra {extra[:5]})")

    records = []
    for r in inputs:
        rec: dict[str, Any] = {"run_id": r.run_id, "design_id": r.design_id, "repeat_idx": r.repeat_idx}
        nominal = r.nominal or r.release
        for k in RELEASE_KEYS:
            rec[k] = getattr(r.release, k)
            rec[f"nom_{k}"] = getattr(nominal, k)
        rec["mu_oil_scale"] = r.lane.mu_oil_scale if r.lane else 1.0
        rec["pin_mass_mean"] = float(np.mean(r.deck.mass)) if r.deck and r.deck.mass else np.nan
        out = vars(by_id[r.run_id]).copy()
        del out["run_id"]
        rec.update(out)
        records.append(rec)
    df = pd.DataFrame.from_records(records).sort_values("run_id", kind="stable").reset_index(drop=True)

    errors = int(df["error"].notna().sum())
    if errors and not allow_errors:
        raise SchemaError(f"{path}: {errors} run(s) reported an error (pass allow_errors=True to keep them)")
    for name in ("sim_settings", "manifest", "design"):
        f = path / f"{name}.json"
        df.attrs[name.replace("sim_", "")] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    return df


def summary(df: pd.DataFrame) -> dict[str, Any]:
    """Headline counts for a dataset (used in checks and the README)."""
    return {
        "runs": len(df),
        "design_points": int(df["design_id"].nunique()),
        "repeats_per_design": sorted(df.groupby("design_id").size().unique().tolist()),
        "errors": int(df["error"].notna().sum()),
        "timeouts": int(df["timeout"].sum()),
        "counter_disagree": int(df["counter_disagree"].sum()),
        "gutter_rate": float(df["gutter"].mean()),
        "strike_rate": float(df["strike"].mean()),
        "entry_rate": float(df["entry_x"].notna().mean()),
        "pins_down_hist": np.bincount(df["pins_down"], minlength=N_CLASSES).tolist(),
    }


# ── Per-design aggregation ───────────────────────────────────────────────────


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """One row per design point: nominal inputs, repeat count, outcome moments and histograms.

    ``p0..p10`` is the empirical pins_down distribution over the repeats (the T-B ground truth);
    ``entry_*_mean/std`` are over the repeats that reached the head-pin plane.
    """
    g = df.groupby("design_id", sort=True)
    agg = g[NOMINAL_COLS].first()
    agg["n"] = g.size()
    agg["n_entry"] = g["entry_x"].count()
    for t in TASK_A_TARGETS:
        agg[f"{t}_mean"] = g[t].mean()
        agg[f"{t}_std"] = g[t].std(ddof=1)
    hist = np.zeros((len(agg), N_CLASSES))
    for i, (_, pins) in enumerate(g["pins_down"]):
        hist[i] = np.bincount(pins.to_numpy(), minlength=N_CLASSES) / len(pins)
    for c in range(N_CLASSES):
        agg[f"p{c}"] = hist[:, c]
    agg["pins_down_mean"] = g["pins_down"].mean()
    agg["p_strike"] = g["strike"].mean()
    agg["p_gutter"] = g["gutter"].mean()
    return agg.reset_index()


# ── Splits ───────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Split:
    """Disjoint sets of design ids. ``name`` identifies the split in results files."""

    name: str
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def check(self, all_ids: np.ndarray | None = None) -> None:
        sets = [set(self.train.tolist()), set(self.val.tolist()), set(self.test.tolist())]
        if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
            raise ValueError(f"split {self.name}: design ids appear in more than one part")
        if all_ids is not None and set().union(*sets) != set(np.asarray(all_ids).tolist()):
            raise ValueError(f"split {self.name}: parts do not cover the design ids")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "train": self.train.tolist(),
            "val": self.val.tolist(),
            "test": self.test.tolist(),
        }


def _sorted(ids: np.ndarray) -> np.ndarray:
    return np.sort(np.asarray(ids, dtype=np.int64))


def split_iid(
    design_ids: np.ndarray, seed: int, fractions: tuple[float, float, float] = (0.7, 0.15, 0.15)
) -> Split:
    """Random split of design points (requirements §6.1: 70/15/15)."""
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("fractions must sum to 1")
    ids = np.unique(design_ids)
    perm = rng_for(seed, 2, 0).permutation(ids)
    n_train = int(round(fractions[0] * len(ids)))
    n_val = int(round(fractions[1] * len(ids)))
    return Split(
        "iid",
        _sorted(perm[:n_train]),
        _sorted(perm[n_train : n_train + n_val]),
        _sorted(perm[n_train + n_val :]),
    )


def split_ood(
    designs: pd.DataFrame, column: str, threshold: float, seed: int, val_fraction: float = 0.15
) -> Split:
    """Holds out every design point with ``designs[column] >= threshold`` as the test set.

    The remaining points are split randomly into train and validation. Example: the OOD-speed
    split is ``split_ood(agg, "nom_v", 9.0, seed)`` (requirements §6.1).
    """
    d = designs.drop_duplicates("design_id")
    test = d.loc[d[column] >= threshold, "design_id"].to_numpy()
    rest = d.loc[d[column] < threshold, "design_id"].to_numpy()
    perm = rng_for(seed, 2, 1).permutation(rest)
    n_val = int(round(val_fraction * len(rest)))
    return Split(
        f"ood_{column}_ge_{threshold:g}", _sorted(perm[n_val:]), _sorted(perm[:n_val]), _sorted(test)
    )


def subsample_train(split: Split, n: int | None, seed: int) -> Split:
    """The first ``n`` training design points of a seeded permutation (``None`` = all).

    Nested by construction: for one seed, the 50-point set is inside the 200-point set
    (data-efficiency curve, requirements §6.1). Validation and test are unchanged.
    """
    if n is None or n >= len(split.train):
        return split
    order = rng_for(seed, 2, 2).permutation(split.train)
    return Split(f"{split.name}_n{n}", _sorted(order[:n]), split.val, split.test)


def select(df: pd.DataFrame, design_ids: np.ndarray) -> pd.DataFrame:
    return df[df["design_id"].isin(np.asarray(design_ids))].reset_index(drop=True)


# ── Task arrays ──────────────────────────────────────────────────────────────


def input_columns(kind: str = "nominal") -> list[str]:
    if kind not in ("nominal", "realised"):
        raise ValueError("kind must be 'nominal' or 'realised'")
    return NOMINAL_COLS if kind == "nominal" else REALISED_COLS


def task_a(df: pd.DataFrame, kind: str = "nominal", return_run_ids: bool = False) -> tuple[np.ndarray, ...]:
    """T-A arrays ``(X, y, design_id)`` for the runs that reached the head-pin plane."""
    rows = df[df["entry_x"].notna() & df["entry_angle"].notna()]
    X = rows[input_columns(kind)].to_numpy(dtype=np.float64)
    y = rows[TASK_A_TARGETS].to_numpy(dtype=np.float64)
    out = (X, y, rows["design_id"].to_numpy())
    return out + (rows["run_id"].to_numpy(),) if return_run_ids else out


def task_b(df: pd.DataFrame, kind: str = "nominal", return_run_ids: bool = False) -> tuple[np.ndarray, ...]:
    """T-B arrays ``(X, pins_down, design_id)`` for every run."""
    X = df[input_columns(kind)].to_numpy(dtype=np.float64)
    out = (X, df["pins_down"].to_numpy(dtype=np.int64), df["design_id"].to_numpy())
    return out + (df["run_id"].to_numpy(),) if return_run_ids else out


# ── Normalisation ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Normaliser:
    """Per-column standardisation fitted on training data only; exported with the model (WP7)."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray, min_std: float = 1e-8) -> Normaliser:
        X = np.asarray(X, dtype=np.float64)
        return cls(X.mean(axis=0), np.maximum(X.std(axis=0), min_std))

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=np.float64) - self.mean) / self.std

    def inverse(self, Z: np.ndarray) -> np.ndarray:
        return np.asarray(Z, dtype=np.float64) * self.std + self.mean

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, list[float]]) -> Normaliser:
        return cls(np.asarray(d["mean"], dtype=np.float64), np.asarray(d["std"], dtype=np.float64))
